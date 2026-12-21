"use strict";

// Behaviour of the CI job helpers: job preparation (native-job.yml) and chained-phase relays.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { describe, test } = require("node:test");
const job = require("../scripts/ci/job");
const chain = require("../scripts/ci/chain");
const { cacheKey } = require("../scripts/ci/cache");
const { appendWorkflowOutputs, appendWorkflowEnv, boundedStepMs, canonicalRunnerTemp } = require("../scripts/native-ci-job");
const { reuseCachedLinuxLlvm } = require("../scripts/native-ci-linux-llvm");
const { tempDir } = require("./common/temp-dir");

/** @param {import("node:test").TestContext} t */
function workspace(t) {
  const root = fs.realpathSync(tempDir(t, "mom-ci-jobs-"));
  const files = { GITHUB_ENV: path.join(root, "env"), GITHUB_OUTPUT: path.join(root, "output") };
  for (const file of Object.values(files)) { fs.writeFileSync(file, ""); }
  return { root, files, environment: { MOM_NATIVE_CI_SUFFIX: "ci-123-2", RUNNER_TEMP: root, ...files }};
}

describe("Native CI job preparation", { skip: process.platform !== "linux" }, () => {
  test("exports work roots and pins and plans exact transfers", t => {
    const { root, files, environment } = workspace(t);
    job.prepareJob({ ...environment, NATIVE_JOB_PINS: "MOM_NATIVE_WINDOWS_GPU_PROFILE=oneapi\nMOM_X_SHA256=" + "a".repeat(64) + "\n",
      NATIVE_JOB_DOWNLOAD: "native-a-@.tar\n native-b-@.tar", NATIVE_JOB_UPLOAD: "native-c-@.tar native-exe-@=out-@/mom",
      NATIVE_JOB_DIAGNOSTICS: "logs-@=/tmp/x-@/*.log" }, root);
    const env = fs.readFileSync(files.GITHUB_ENV, "utf8"), output = fs.readFileSync(files.GITHUB_OUTPUT, "utf8");
    assert.match(env, /^MOM_NATIVE_LINUX_SDK_DIR=\/tmp\/mom-native-llvm21-sdk-ci-123-2$/m);
    assert.match(env, /^MOM_NATIVE_WINDOWS_GPU_DIR=\/tmp\/mom-native-windows-gpu-oneapi-ci-123-2$/m);
    assert.match(env, /^MOM_X_SHA256=a{64}$/m);
    assert.match(output, /^pattern=\{native-a-ci-123-2\.tar,native-b-ci-123-2\.tar\}$/m);
    assert.match(output, new RegExp("^upload_1=" + path.join(root, "native-c-ci-123-2.tar") + "$\\nupload_1_name=$", "m"));
    assert.match(output, new RegExp("^upload_2=" + path.join(root, "out-ci-123-2/mom") + "$\\nupload_2_name=native-exe-ci-123-2$", "m"));
    assert.match(output, /^diagnostics_name=logs-ci-123-2$\ndiagnostics_path=\/tmp\/x-ci-123-2\/\*\.log$/m);
  });

  test("rejects a work root left by an earlier job on the same runner", t => {
    const { root, files, environment } = workspace(t);
    fs.mkdirSync(path.join(root, "mom-native-llvm21-sdk-ci-123-2"));
    assert.throws(() => job.prepareJob(environment, root), /work roots from an earlier job/);
    assert.equal(fs.readFileSync(files.GITHUB_ENV, "utf8"), "");
  });

  test("rejects empty, repeated or unprefixed pins and malformed transfers", () => {
    assert.throws(() => job.parsePins("MOM_A="), /malformed, empty or repeated/);
    assert.throws(() => job.parsePins("MOM_A=1\nMOM_A=2"), /malformed, empty or repeated/);
    assert.throws(() => job.parsePins("PATH=/tmp"), /malformed/);
    assert.throws(() => job.downloadPattern([ "../x.tar" ]), /plain file names/);
    assert.throws(() => job.uploadPlan([ "a", "b", "c", "d", "e" ], "/r"), /at most 4/);
    assert.throws(() => job.uploadPlan([ "raw-*.tar" ], "/r"), /malformed/);
    assert.throws(() => job.uploadPlan([ "dist=out/a.tar=old" ], "/r"), /malformed/);
    assert.throws(() => job.uploadPlan([ "=a.tar" ], "/r"), /malformed/);
    assert.deepEqual(job.uploadPlan([ "dist=out/*.tar", "a.tar", "/abs/b.tar" ], "/r"), [
      { name: "dist", path: "/r/out/*.tar" }, { name: "", path: "/r/a.tar" }, { name: "", path: "/abs/b.tar" },
    ]);
    assert.equal(job.downloadPattern([ "one.tar" ]), "one.tar");
    assert.throws(() => job.nativeCiEnvironment({ MOM_NATIVE_CI_SUFFIX: "../x" }), /MOM_NATIVE_CI_SUFFIX/);
  });
});

describe("Chained CI phases", { skip: process.platform !== "linux" }, () => {
  test("hand off outputs, retire consumed inputs and reset only new work roots", t => {
    const { root, environment } = workspace(t), deadline = String(Math.floor(Date.now() / 1000) + 3600),
      existing = path.join(root, "kept-ci-123-2");
    fs.mkdirSync(existing);
    const context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: deadline });
    const state = path.join(root, "state-ci-123-2.tar"), extracted = path.join(root, "extracted-ci-123-2"), other = path.join(root, "unrelated");
    fs.writeFileSync(state, "state");
    fs.mkdirSync(path.join(extracted, "ro"), { recursive: true });
    fs.writeFileSync(path.join(extracted, "ro", "file"), "x");
    fs.chmodSync(path.join(extracted, "ro"), 0o500);
    fs.mkdirSync(other);
    chain.handOff(context, [ "state-ci-123-2.tar" ]);
    assert.equal(fs.readFileSync(path.join(context.incoming, "state-ci-123-2.tar"), "utf8"), "state");
    assert.throws(() => chain.handOff(context, [ "state-ci-123-2.tar" ]), /ENOENT/);
    fs.writeFileSync(path.join(root, "final-ci-123-2.tar"), "final");
    chain.resetWorkRoots(context, [ "final-ci-123-2.tar" ]);
    assert.deepEqual([ fs.existsSync(extracted), fs.existsSync(existing), fs.existsSync(other), fs.existsSync(path.join(root, "final-ci-123-2.tar")) ],
      [ false, true, true, true ]);
    chain.retire(context, [ "state-ci-123-2.tar" ]);
    assert.equal(fs.existsSync(path.join(context.incoming, "state-ci-123-2.tar")), false);
    fs.writeFileSync(path.join(context.incoming, "keep-ci-123-2.tar"), "keep");
    for (const name of [ "../keep-ci-123-2.tar", ".", "..", "" ]) {
      assert.throws(() => chain.handOff(context, [ name ]), /must name one incoming file/);
      assert.throws(() => chain.retire(context, [ name ]), /must name one incoming file/);
    }
    assert.equal(fs.readFileSync(path.join(context.incoming, "keep-ci-123-2.tar"), "utf8"), "keep");
  });

  test("bounds each phase by 55 minutes and the job deadline, and runs phases with fresh workflow files", t => {
    const { environment } = workspace(t), now = Date.now(), deadline = Math.floor(now / 1000) + 600;
    const context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: String(deadline) });
    assert.equal(chain.phaseDeadline(context, now), String(deadline));
    assert.equal(chain.phaseDeadline({ ...context, deadlineEpoch: deadline + 7200 }, now), String(Math.floor(now / 1000) + 3300));
    assert.throws(() => chain.phaseDeadline(context, (deadline - 60) * 1000), /no time for the next phase/);
    assert.ok(context.runDeadlineEpoch > deadline);
    const script = "const fs=require('node:fs');fs.appendFileSync(process.env.GITHUB_OUTPUT,'bundle_sha256=" + "b".repeat(64) + "\\n');" +
      "fs.appendFileSync(process.env.GITHUB_ENV,'MOM_Y=1\\n');";
    const result = chain.runPhaseCommand(context, "phase", [ process.execPath, "-e", script ], process.env);
    assert.deepEqual(result, { outputs: { bundle_sha256: "b".repeat(64) }, exported: { MOM_Y: "1" }});
    assert.equal(chain.requiredOutput(result.outputs, "bundle_sha256"), "b".repeat(64));
    assert.throws(() => chain.requiredOutput(result.outputs, "manifest_sha256"), /did not report/);
    assert.throws(() => chain.runPhaseCommand(context, "fails", [ process.execPath, "-e", "process.exit(3)" ], process.env), /phase failed: fails/);
    assert.throws(() => chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: "1000000000" }), /MOM_CI_DEADLINE_EPOCH aggregate deadline is invalid or expired/);
  });
});

describe("Cached SDK work roots", { skip: process.platform !== "linux" }, () => {
  test("a restored Linux LLVM root that fails admission is removed so the job rebuilds it", t => {
    const { root } = workspace(t), sdkRoot = path.join(root, "mom-native-llvm21-sdk-ci-123-2"), output = path.join(sdkRoot, "linux-llvm21-sdk");
    assert.equal(reuseCachedLinuxLlvm({ sdkRoot, output }), false, "a cache miss builds from scratch");
    fs.mkdirSync(path.join(output, "build"), { recursive: true });
    fs.writeFileSync(path.join(output, "result.json"), "{}\n");
    fs.chmodSync(path.join(output, "build"), 0o500);
    assert.equal(reuseCachedLinuxLlvm({ sdkRoot, output }), false);
    assert.equal(fs.existsSync(sdkRoot), false);
  });

  test("cache keys exist only for the maintained SDK roots", () => {
    assert.throws(() => cacheKey("windows-everything", { MOM_NATIVE_CI_SUFFIX: "ci", MOM_BUILD_JOBS: "4" }), /Unknown native CI cache/);
  });
});

describe("Workflow stage deadlines", () => {
  test("every stage deadline a CI script reads is set by a workflow or derived by a CI wrapper", () => {
    // The CI restructure dropped the Windows GPU factory's deadline, so every GPU job failed its first check.
    const repo = path.join(__dirname, ".."), workflows = path.join(repo, ".github/workflows"), ci = path.join(repo, "scripts/ci");
    const read = (/** @type {string} */ dir) => fs.readdirSync(dir).filter(name => /\.(js|yml)$/.test(name))
      .map(name => fs.readFileSync(path.join(dir, name), "utf8")).join("\n");
    const scripts = read(path.join(repo, "scripts")), wrappers = read(ci), workflowText = read(workflows);
    const readNames = new Set([ ...scripts.matchAll(/(?:environment|env|process\.env)\[\s*"(MOM_[A-Z_]*DEADLINE_EPOCH)"\s*\]/g) ]
      .map(match => match[1] || ""));
    assert.ok(readNames.has("MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH"));
    for (const name of readNames) {
      const set = new RegExp(`\\b${name}=`).test(workflowText) || new RegExp(`\\b${name}:`).test(wrappers);
      assert.ok(set, `${name} is read by a CI script but no workflow sets it and no CI wrapper derives it`);
    }
  });
});

describe("Shared CI workflow file, runner temp, and timeout helpers", { skip: process.platform !== "linux" }, () => {
  test("appendWorkflowOutputs and appendWorkflowEnv validate paths, links, keys, and single-line values", t => {
    const { root, files, environment } = workspace(t);
    appendWorkflowOutputs(environment, { bundle_sha256: "a".repeat(64), status: "ok" });
    appendWorkflowEnv(environment, { MOM_TEST_FLAG: "enabled", MOM_RUN_ID: "42" });
    assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), `bundle_sha256=${"a".repeat(64)}\nstatus=ok\n`);
    assert.equal(fs.readFileSync(files.GITHUB_ENV, "utf8"), "MOM_TEST_FLAG=enabled\nMOM_RUN_ID=42\n");

    assert.throws(() => appendWorkflowOutputs(environment, {}), /existing regular GITHUB_OUTPUT/);
    assert.throws(() => appendWorkflowOutputs(environment, { BAD_KEY: "1" }), /existing regular GITHUB_OUTPUT/);
    assert.throws(() => appendWorkflowEnv(environment, { bad_key: "1" }), /existing regular GITHUB_ENV/);
    for (const badValue of [ "a\nb", "a\rb", "a\0b" ]) {
      assert.throws(() => appendWorkflowOutputs(environment, { out_key: badValue }), /single-line values/);
    }
    assert.throws(() => appendWorkflowOutputs({ GITHUB_OUTPUT: "relative-output" }, { out_key: "1" }), /existing regular GITHUB_OUTPUT/);
    assert.throws(() => appendWorkflowOutputs({ GITHUB_OUTPUT: path.join(root, "missing") }, { out_key: "1" }), /existing regular GITHUB_OUTPUT/);
    assert.throws(() => appendWorkflowOutputs({ GITHUB_OUTPUT: root }, { out_key: "1" }), /existing regular GITHUB_OUTPUT/);

    const linked = path.join(root, "linked-output"), hard = path.join(root, "hard-env");
    fs.symlinkSync(files.GITHUB_OUTPUT, linked);
    fs.linkSync(files.GITHUB_ENV, hard);
    assert.throws(() => appendWorkflowOutputs({ GITHUB_OUTPUT: linked }, { out_key: "1" }), /existing regular GITHUB_OUTPUT/);
    assert.throws(() => appendWorkflowEnv({ GITHUB_ENV: hard }, { MOM_X: "1" }), /existing regular GITHUB_ENV/);
  });

  test("appendWorkflowFile rejects a symlink swap between lstat and open/fstat", t => {
    const { root, files } = workspace(t), decoy = path.join(root, "decoy"), swapped = path.join(root, "swapped-output");
    fs.writeFileSync(decoy, "decoy\n");
    fs.writeFileSync(swapped, "");
    const open = fs.openSync;
    fs.openSync = /** @type {typeof fs.openSync} */ ((...args) => {
      if (args[0] === swapped) {
        fs.unlinkSync(swapped);
        fs.symlinkSync(decoy, swapped);
      }
      return Reflect.apply(open, fs, args);
    });
    try {
      assert.throws(() => appendWorkflowOutputs({ GITHUB_OUTPUT: swapped }, { out_key: "1" }), /ELOOP|changed before append/);
    } finally { fs.openSync = open; }
    assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), "");
    assert.equal(fs.readFileSync(decoy, "utf8"), "decoy\n");
  });

  test("canonicalRunnerTemp and boundedStepMs reject invalid directories and exhausted budgets", t => {
    const { root, files } = workspace(t), alias = path.join(root, "temp-alias");
    fs.symlinkSync(root, alias, "dir");
    assert.equal(canonicalRunnerTemp({ RUNNER_TEMP: root }), root);
    for (const bad of [ "", "relative-temp", path.join(root, "missing"), files.GITHUB_OUTPUT, alias ]) {
      assert.throws(() => canonicalRunnerTemp({ RUNNER_TEMP: bad }, "Fixture CI"), /Fixture CI needs a canonical RUNNER_TEMP/);
    }
    assert.equal(boundedStepMs(100_000, 30_000, 5_000, "Expired", 50_000), 30_000);
    assert.equal(boundedStepMs(100_000, 60_000, 5_000, "Expired", 80_000), 15_000);
    assert.throws(() => boundedStepMs(100_000, 60_000, 5_000, "Expired", 94_500), /Expired/);
    assert.throws(() => boundedStepMs(NaN, 60_000, 5_000, "Expired", 0), /Expired/);
  });
});
