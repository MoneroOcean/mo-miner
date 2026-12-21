"use strict";

// Behaviour of the CI job helpers: job preparation (native-job.yml) and private multi-phase builds.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const path = require("node:path");
const { describe, test } = require("node:test");
const job = require("../scripts/ci/job");
const chain = require("../scripts/ci/chain");
const { cacheKey } = require("../scripts/ci/cache");
const { appendWorkflowOutputs, appendWorkflowEnv, boundedStepMs, canonicalRunnerTemp } = require("../scripts/native-ci-job");
const { reuseCachedLinuxLlvm } = require("../scripts/native-ci-linux-llvm");
const { tempDir } = require("./common/temp-dir");

/** @param {string} bytes */
function sha256(bytes) { return createHash("sha256").update(bytes).digest("hex"); }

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
  test("uses independent Linux and Windows sequences and keeps workflow files out of children", t => {
    const { environment } = workspace(t);
    assert.deepEqual(require("../scripts/ci/linux-jit").phases, [ "configure", "support", "targets", "frontend", "link", "static-dpcpp" ]);
    assert.deepEqual(require("../scripts/ci/windows-jit").phases, [ "configure", "support", "targets", "frontend", "link" ]);
    assert.deepEqual(chain.childEnvironment({ ...environment, GITHUB_PATH: "path", GITHUB_STEP_SUMMARY: "summary", GITHUB_STATE: "state" }),
      { RUNNER_TEMP: environment.RUNNER_TEMP, MOM_NATIVE_CI_SUFFIX: "ci-123-2" });
  });

  test("JIT phases share one fresh private directory and require every original receipt before reuse", t => {
    const { root } = workspace(t), epoch = String(Math.floor(Date.now() / 1000) + 600),
      { jitWorkspace } = require("../scripts/native-ci-linux-jit"),
      phases = [ "configure", "support", "targets", "frontend", "link" ];
    for (const fault of [ "none", "stale", "interrupted", "extra", "changed", "swapped", "rewritten", "permissions" ]) {
      const output = path.join(root, fault), build = path.join(output, "build"), object = path.join(build, "object"),
        receipt = path.join(output, "stage-configure.json"), audited = /** @type {string[]} */ ([]),
        compiler = jitWorkspace(output, phase => audited.push(phase));
      const unexpected = () => assert.fail("a stale or out-of-order phase reached the child");
      assert.throws(() => compiler.compile("link", epoch, unexpected), /in order/);
      if (fault === "stale") {
        fs.mkdirSync(output);
        assert.throws(() => compiler.compile("configure", epoch, unexpected), /not fresh/);
        continue;
      }
      /** @param {string} stage */
      function run(stage) {
        if (stage === "configure") {
          fs.mkdirSync(output, { mode: 0o700 }); fs.mkdirSync(build);
          for (const file of [ "before.json", "configured-tools.json", "commands.log", "commands.stderr.log" ]) {
            fs.writeFileSync(path.join(output, file), "");
          }
        } else { fs.writeFileSync(path.join(output, "dependencies-" + stage + ".log"), "deps"); }
        fs.writeFileSync(object, stage);
        fs.writeFileSync(path.join(output, stage + ".log"), "log");
        if (fault !== "interrupted") { fs.writeFileSync(path.join(output, "stage-" + stage + ".json"), stage); }
        if (stage === "link") { fs.writeFileSync(path.join(output, "result.json"), "linked"); }
      }
      if (fault === "interrupted") {
        assert.throws(() => compiler.compile("configure", epoch, () => run("configure")), /incomplete/);
        assert.throws(() => compiler.compile("support", epoch, unexpected), /in order/);
        assert.throws(() => compiler.compile("configure", epoch, unexpected), /not fresh/);
        continue;
      }
      compiler.compile("configure", epoch, () => run("configure"));
      assert.throws(() => compiler.compile("configure", epoch, unexpected), /in order/);
      if (fault === "none") {
        for (const phase of phases.slice(1)) { compiler.compile(phase, epoch, () => run(phase)); }
        compiler.verify(epoch);
        assert.deepEqual(audited, phases);
        assert.throws(() => compiler.compile("link", epoch, unexpected), /in order/);
        fs.writeFileSync(object, "mutated link");
        assert.throws(() => compiler.verify(epoch), /build changed/);
        continue;
      }
      if (fault === "extra") { fs.writeFileSync(path.join(output, "result.json"), "premature"); }
      if (fault === "changed") { fs.writeFileSync(object, "changed"); }
      if (fault === "swapped") { fs.renameSync(output, output + "-old"); fs.mkdirSync(output, { mode: 0o700 }); }
      if (fault === "permissions") { fs.chmodSync(output, 0o755); }
      assert.throws(() => compiler.compile("support", epoch, fault === "rewritten" ? () => {
        run("support"); fs.writeFileSync(receipt, "configure");
      } : unexpected), /private directory|unknown entries|build changed|inventory changed/);
      assert.deepEqual(audited, [ "configure" ]);
    }
  });

  test("retains original input bytes, identities, modes and complete directory inventories across children", t => {
    const { root } = workspace(t), epoch = String(Math.floor(Date.now() / 1000) + 600);
    for (const change of [ "content", "same bytes", "mode", "extra", "empty", "swap", "missing", "alias", "symlink" ]) {
      const dir = path.join(root, change), file = path.join(dir, "source"), extra = path.join(dir, "extra");
      fs.mkdirSync(dir, { mode: 0o700 }); fs.writeFileSync(file, "source");
      fs.symlinkSync("source", path.join(dir, "link"));
      const verify = chain.pinInputs([ dir ], epoch);
      verify(epoch);
      switch (change) {
        case "content": fs.writeFileSync(file, "forged"); break;
        case "same bytes": fs.writeFileSync(extra, "source"); fs.renameSync(extra, file); break;
        case "mode": fs.chmodSync(file, 0o400); break;
        case "extra": fs.writeFileSync(extra, "new"); break;
        case "empty": fs.mkdirSync(extra); break;
        case "swap": fs.renameSync(dir, dir + "-old"); fs.symlinkSync(dir + "-old", dir); break;
        case "missing": fs.unlinkSync(file); break;
        case "alias": fs.linkSync(file, extra); break;
        case "symlink": fs.symlinkSync(root, extra); break;
        default: assert.fail(change);
      }
      assert.throws(() => verify(epoch), /changed|aliased|symlink|canonical|ENOENT/, change);
    }
  });

  test("a literal replacement character cannot hide malformed UTF-8 names or link targets", t => {
    const { root } = workspace(t), dir = path.join(root, "input"), epoch = String(Math.floor(Date.now() / 1000) + 600),
      raw = Buffer.from([ 0xff ]), file = Buffer.concat([ Buffer.from(dir + "/"), raw ]);
    fs.mkdirSync(dir);
    fs.writeFileSync(path.join(dir, "\uFFFD"), "valid");
    fs.writeFileSync(path.join(dir, "\uFEFFname"), "BOM");
    const verify = chain.pinInputs([ dir ], epoch);
    verify(epoch);
    try {
      fs.writeFileSync(file, "hidden payload");
      assert.throws(() => chain.pinInputs([ dir ], epoch), /utf-8/i);
      fs.unlinkSync(file);
      fs.symlinkSync("../output", file);
      assert.throws(() => verify(epoch), /utf-8/i);
    } finally { fs.unlinkSync(file); }
    fs.symlinkSync(raw, path.join(dir, "invalid-target"));
    assert.throws(() => chain.pinInputs([ dir ], epoch), /utf-8/i);
  });

  test("toolchain aliases bind the exact admitted SDK and library roots", t => {
    const { root } = workspace(t), sdk = path.join(root, "sdk"), aliases = path.join(root, "bin"),
      tool = path.join(sdk, "llvm-ar"), alias = path.join(aliases, "llvm-lib"), epoch = String(Math.floor(Date.now() / 1000) + 600);
    fs.mkdirSync(sdk); fs.mkdirSync(aliases);
    fs.writeFileSync(tool, "tool"); fs.symlinkSync(tool, alias);
    assert.throws(() => chain.pinInputs([ aliases ], epoch), /symlink escapes/);
    const verify = chain.pinInputs([ sdk, aliases ], epoch);
    verify(epoch);
    fs.writeFileSync(tool, "substituted");
    assert.throws(() => verify(epoch), /inventory changed/);
    fs.unlinkSync(alias); fs.symlinkSync(path.join(root, "output"), alias);
    assert.throws(() => chain.pinInputs([ sdk, aliases ], epoch), /symlink escapes/);
  });

  test("refuses expired inventories, special paths and insufficient disk before packing", t => {
    const { root } = workspace(t), stat = fs.statfsSync(root, { bigint: true });
    assert.throws(() => chain.inventory(root, Date.now()), /time bound/);
    const file = path.join(root, "oversized");
    fs.writeFileSync(file, ""); fs.truncateSync(file, 16 * 1024 ** 3 + 1);
    assert.throws(() => chain.inventory(root, Date.now() + 10000), /oversized/);
    t.mock.method(fs, "statfsSync", () => ({ ...stat, bsize: 1024n ** 3n, bavail: 5n }));
    chain.checkSpace(root, 1024 ** 3);
    assert.throws(() => chain.checkSpace(root, 1024 ** 3 + 1), /Insufficient disk/);
    assert.throws(() => chain.checkSpace(root, 6 * 1024 ** 3), /Insufficient disk/);
  });

  test("bounds each phase by 55 minutes, the job deadline and one original run", t => {
    const { environment } = workspace(t), now = Date.now(), deadline = Math.floor(now / 1000) + 600;
    const context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: String(deadline) });
    assert.equal(chain.phaseDeadline(context, now), String(deadline));
    assert.equal(chain.phaseDeadline({ ...context, deadlineEpoch: deadline + 7200 }, now), String(Math.floor(now / 1000) + 3300));
    assert.throws(() => chain.phaseDeadline(context, (deadline - 60) * 1000), /no time for the next phase/);
    assert.ok(context.runDeadlineEpoch > deadline);
    assert.throws(() => chain.remaining(String(deadline), 500000, 600000), /deadline expired/);
    assert.throws(() => chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: "1000000000" }), /MOM_CI_DEADLINE_EPOCH aggregate deadline is invalid or expired/);
  });

  test("a failed seal exposes no partial upload, preserves competing files, and never publishes early", async t => {
    const { root, environment, files } = workspace(t), epoch = String(Math.floor(Date.now() / 1000) + 600),
      context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: epoch }),
      output = { bundle: path.join(root, "state.tar"), manifest: path.join(root, "state.json") },
      pins = { bundle_sha256: sha256("archive"), manifest_sha256: sha256("manifest"), bundle_bytes: "7" };
    for (const failure of [ "missing", "race", "pin", "size" ]) {
      await assert.rejects(chain.sealArtifacts(context, epoch, output, staged => {
        fs.writeFileSync(staged.bundle, "archive");
        if (failure !== "missing") { fs.writeFileSync(staged.manifest, "manifest"); }
        if (failure === "race") { fs.writeFileSync(output.manifest, "another writer"); }
        if (failure === "size") { return { ...pins, bundle_bytes: "6" }; }
        return failure === "pin" ? { ...pins, manifest_sha256: sha256("other") } : pins;
      }), failure === "missing" ? /ENOENT/ : failure === "race" ? /EEXIST/ : /pins changed/);
      if (failure === "race") {
        assert.equal(fs.readFileSync(output.manifest, "utf8"), "another writer");
        fs.unlinkSync(output.manifest);
      }
      assert.ok(!fs.existsSync(output.bundle) && !fs.existsSync(output.manifest));
      assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), "");
    }
    await chain.sealArtifacts(context, epoch, output, staged => {
      fs.writeFileSync(staged.bundle, "archive"); fs.writeFileSync(staged.manifest, "manifest");
      assert.ok(!fs.existsSync(output.bundle) && !fs.existsSync(output.manifest));
      return pins;
    });
    assert.equal(fs.statSync(output.bundle).nlink, 1);
    assert.equal(fs.readFileSync(output.manifest, "utf8"), "manifest");
    assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), Object.entries(pins).map(([ key, pin ]) => key + "=" + pin + "\n").join(""));
  });

  test("sealing rehashes a staged file rewritten after pinning with the original size and mtime", async t => {
    const { root, environment, files } = workspace(t), epoch = String(Math.floor(Date.now() / 1000) + 600),
      context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: epoch }),
      bundle = path.join(root, "bundle"), link = fs.linkSync;
    t.mock.method(fs, "linkSync", (/** @type {string} */ source, /** @type {string} */ target) => {
      fs.writeFileSync(source, "CHANGED");
      fs.utimesSync(source, 100, 100);
      link(source, target);
    });
    await assert.rejects(chain.sealArtifacts(context, epoch, { bundle }, staged => {
      fs.writeFileSync(staged.bundle, "archive"); fs.utimesSync(staged.bundle, 100, 100);
      return { bundle_sha256: sha256("archive"), bundle_bytes: "7" };
    }), /pins changed: bundle_sha256/);
    assert.ok(!fs.existsSync(bundle));
    assert.equal(fs.statSync(files.GITHUB_OUTPUT).size, 0);
  });

  test("sealing verifies the separate Windows JIT configuration and publishes only its two original pins", async t => {
    const { root, environment, files } = workspace(t), epoch = String(Math.floor(Date.now() / 1000) + 600),
      context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: epoch }), config = path.join(root, "config"),
      output = { state_bundle: path.join(root, "link.tar") }, pins = { state_bundle_sha256: sha256("linked"), config_sha256: sha256("config") };
    const seal = () => chain.sealArtifacts(context, epoch, output, staged => {
      fs.writeFileSync(staged.state_bundle, "linked");
      return pins;
    }, { config });
    fs.writeFileSync(config, "forged");
    await assert.rejects(seal(), /pins changed: config_sha256/);
    assert.ok(!fs.existsSync(output.state_bundle));
    fs.writeFileSync(config, "config");
    await seal();
    assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), "state_bundle_sha256=" + pins.state_bundle_sha256 + "\nconfig_sha256=" + pins.config_sha256 + "\n");
  });

  test("an unlink failure during rollback preserves the seal error and does not strand later files", async t => {
    const { root, environment, files } = workspace(t), epoch = String(Math.floor(Date.now() / 1000) + 600),
      context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: epoch }),
      bundle = path.join(root, "state.tar"), manifest = path.join(root, "state.json"), unlink = fs.unlinkSync,
      denied = Object.assign(new Error("denied"), { code: "EACCES" }), report = t.mock.method(console, "error", () => undefined);
    t.mock.method(fs, "unlinkSync", (/** @type {fs.PathLike} */ file) => {
      if (file === bundle) { throw denied; }
      unlink(file);
    });
    await assert.rejects(chain.sealArtifacts(context, epoch, { bundle, manifest }, staged => {
      fs.writeFileSync(staged.bundle, "archive"); fs.writeFileSync(staged.manifest, "manifest");
      return { bundle_sha256: sha256("wrong"), manifest_sha256: sha256("manifest") };
    }), /pins changed/);
    assert.equal(report.mock.calls[0]?.arguments[1], denied);
    assert.ok(fs.existsSync(bundle) && !fs.existsSync(manifest));
    assert.equal(fs.statSync(files.GITHUB_OUTPUT).size, 0);
  });

  test("a short workflow write followed by ENOSPC rolls back both the output and the installed bundle", async t => {
    const { root, environment, files } = workspace(t), epoch = String(Math.floor(Date.now() / 1000) + 600),
      context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: epoch }), bundle = path.join(root, "bundle"),
      full = Object.assign(new Error("full"), { code: "ENOSPC" }), write = fs.writeSync,
      output = fs.statSync(files.GITHUB_OUTPUT).ino, pins = { bundle_sha256: sha256("archive") };
    let writes = 0;
    t.mock.method(fs, "writeSync", (/** @type {number} */ fd, /** @type {Buffer} */ data, /** @type {unknown[]} */ ...args) => {
      if (fs.fstatSync(fd).ino !== output) { return Reflect.apply(write, fs, [ fd, data, ...args ]); }
      if (++writes === 1) { return write(fd, data, 0, 4, null); }
      throw full;
    });
    await assert.rejects(chain.sealArtifacts(context, epoch, { bundle }, staged => {
      fs.writeFileSync(staged.bundle, "archive");
      return pins;
    }), error => error === full);
    assert.equal(writes, 2);
    assert.equal(fs.statSync(files.GITHUB_OUTPUT).size, 0);
    assert.ok(!fs.existsSync(bundle));
  });

  test("a stalled workflow append preserves any previously published records", t => {
    const { environment, files } = workspace(t), previous = "earlier=record\n", write = fs.writeSync;
    fs.writeFileSync(files.GITHUB_OUTPUT, previous);
    let writes = 0;
    t.mock.method(fs, "writeSync", (/** @type {number} */ fd, /** @type {Buffer} */ data) => {
      if (++writes === 1) { return write(fd, data, 0, 4, null); }
      if (writes > 2) { assert.fail("retried a stalled append"); }
      return 0;
    });
    assert.throws(() => appendWorkflowOutputs(environment, { key: "value" }), /no progress/);
    assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), previous);
  });

  test("a swap just before the append stat cannot substitute a fresh output file", t => {
    const { environment, files } = workspace(t), output = files.GITHUB_OUTPUT, lstat = fs.lstatSync,
      context = chain.chainContext({ ...environment, MOM_CI_DEADLINE_EPOCH: String(Math.floor(Date.now() / 1000) + 600) });
    t.mock.method(fs, "lstatSync", (/** @type {fs.PathLike} */ file, /** @type {fs.StatOptions} */ options) => {
      if (file === output && options?.throwIfNoEntry === false) {
        fs.renameSync(output, output + ".original");
        fs.writeFileSync(output, "");
      }
      return lstat(file, options);
    });
    assert.throws(() => context.publish({ config_sha256: sha256("config") }), /changed before append/);
    assert.equal(fs.statSync(output).size, 0);
    assert.equal(fs.statSync(output + ".original").size, 0);
  });

  test("publishes final pins together only to the untouched original workflow file", t => {
    const { environment, files } = workspace(t), context = chain.chainContext({ ...environment,
        MOM_CI_DEADLINE_EPOCH: String(Math.floor(Date.now() / 1000) + 600) }), hash = "a".repeat(64);
    for (const bad of [ "", "bad", hash + "\nforged=x" ]) {
      assert.throws(() => context.publish({ state_bundle_sha256: hash, config_sha256: bad }), /pins changed/);
      assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), "");
    }
    assert.throws(() => context.publish({ bundle_sha256: hash, bundle_bytes: "9007199254740992" }), /pins changed/);
    fs.renameSync(files.GITHUB_OUTPUT, files.GITHUB_OUTPUT + ".old");
    fs.writeFileSync(files.GITHUB_OUTPUT, "");
    assert.throws(() => context.publish({ config_sha256: hash }), /changed before append/);
    assert.equal(fs.readFileSync(files.GITHUB_OUTPUT, "utf8"), "");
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
    const sdkEnvironment = require("../scripts/native-ci-windows-llvm").windowsHostSdkEnvironment("/tmp", "ci", 1);
    for (const name of readNames) {
      const set = Object.hasOwn(sdkEnvironment, name) || new RegExp(`\\b${name}=`).test(workflowText) || new RegExp(`\\b${name}:`).test(wrappers);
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
