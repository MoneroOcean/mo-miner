"use strict";

const { assert, fs, os, path, test, tempDir: baseTempDir, writeFile, writeFiles, writeJson, initGitRepo,
  packTarFixture, runNode, assertThrowsEach, assertRows, fixtureTest, plainTempDir, readJson, describe, spawnSync,
  repo, assertMatches, assertProperties, rewriteReadOnly, sha256, mkdir } = require("./common/host-test");
const hostJob = require("../scripts/ci/windows-host");
const ci = require("../scripts/native-ci-job");
const { fileHash } = require("../scripts/build-source-inputs");
const { windowsHostComponentFixture, fixture, psQuote } = require("./common/local-native-windows");
const { stageWindowsDpcppComponent,
  windowsDpcppComponentInputs } = require("../scripts/native-windows-dpcpp-component");
const { jobEnvironment, sealComponent } = require("../scripts/ci/windows-dpcpp");
const { randomUUID } = require("node:crypto");
const ci_1 = require("../scripts/native-ci-windows-llvm");

const tempDir = (t, parent = os.tmpdir()) =>
  baseTempDir(t, "mom-native-windows-host-job-", parent === os.tmpdir(), parent);

/** Unique run attempt so fixed /tmp restore roots never collide between test runs. */
function uniqueRun() {
  const runId = String(Date.now()) + String(process.pid).padStart(6, "0");
  return { runId, attempt: "2", suffix: "ci-" + runId + "-2" };
}

const epoch = offsetSeconds => String(Math.floor(Date.now() / 1000) + offsetSeconds);
const pinEnvironment = () => ({
  MOM_NATIVE_CI_SUFFIX: "ci-123456-2", MOM_CI_DEADLINE_EPOCH: epoch(3300),
  ...Object.fromEntries(Object.values(hostJob.inputPins).map(name => [ name, "a".repeat(64) ])),
});

test.describe("Windows static host-component CI", { skip: process.platform !== "linux" && "Linux-hosted Windows build job harness" }, () => {
  test("pins validates every external pin and the job budget before writing same-run artifact names", t => {
    const output = path.join(tempDir(t), "output"), environment = { GITHUB_OUTPUT: output, ...pinEnvironment() };
    fs.writeFileSync(output, "");
    hostJob.validatePins(environment);
    const text = fs.readFileSync(output, "utf8");
    assert.equal(text.trim().split("\n").length, 10);
    assert.match(text, /^linux_sdk_archive=native-linux-llvm21-sdk-ci-123456-2\.tar$/m);
    assert.match(text, /^windows_state_archive=native-windows-llvm-state-ci-123456-2-audited\.tar$/m);
    assert.match(text, /^windows_state_manifest=native-windows-llvm-state-ci-123456-2-audited\.json$/m);
    assert.match(text, /^hip_headers_archive=native-rocm-hip-headers-ci-123456-2\.tar$/m);
    assertThrowsEach(overrides => hostJob.validatePins({ ...environment, ...overrides }), [
      [{ MOM_NATIVE_LINUX_DPCPP_CUDA_MANIFEST_SHA256: "f".repeat(63) }, /Missing or malformed DPCPP_CUDA_MANIFEST pin/ ],
      [{ MOM_CI_DEADLINE_EPOCH: epoch(120) }, /Insufficient budget/ ],
      [{ MOM_CI_DEADLINE_EPOCH: epoch(-1) }, /MOM_CI_DEADLINE_EPOCH aggregate deadline is invalid or expired/ ],
      [{ MOM_CI_DEADLINE_EPOCH: "12345" }, /invalid or expired/ ],
    ]);
    assert.equal(fs.readFileSync(output, "utf8"), text, "rejected pins or deadlines must not publish artifact names");
  });

  test("the job deadline is the earlier of MOM_CI_DEADLINE_EPOCH and the original Windows LLVM run deadline", () => {
    const now = Math.floor(Date.now() / 1000), environment = { MOM_CI_DEADLINE_EPOCH: String(now + 3300) };
    const deadlines = runDeadline => hostJob.jobDeadlines(environment, runDeadline, now);
    assert.deepEqual(deadlines(String(now + 7200)), { runEpoch: now + 7200, jobEpoch: now + 3300 });
    assert.deepEqual(deadlines(String(now + 600)), { runEpoch: now + 600, jobEpoch: now + 600 });
    assertThrowsEach(deadlines, [ String(now), String(now + 8 * 3600 + 1) ], /expired or exceeds eight hours/);
    assert.throws(() => deadlines(1234567890), /Invalid original Windows LLVM run deadline/);
    assert.throws(() => hostJob.jobDeadlines({ MOM_CI_DEADLINE_EPOCH: String(now) }, String(now + 600), now), /MOM_CI_DEADLINE_EPOCH/);
    const derived = hostJob.jobEnvironment("/runner/temp", "ci-123456-2",
      { runEpoch: now + 7200, jobEpoch: now + 3300 });
    assert.equal(derived.MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH, String(now + 7200));
    assert.equal(derived.MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH, String(now + 3300));
    assert.equal(derived.MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH, String(now + 3300));
    assert.equal(derived.MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR, "/runner/temp/mom-native-windows-host-sdk-ci-123456-2/native-windows-host-sdk-ci-123456-2");
    assert.equal(derived.MOM_NATIVE_WINDOWS_HOST_SDK_METADATA_TAR, "/runner/temp/native-windows-host-sdk-ci-123456-2-metadata.tar");
    assert.equal(derived.MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR, "/runner/temp/mom-native-windows-llvm21-descriptor-ci-123456-2");
  });

  test("job admission reads the run deadline only from the externally pinned flat Windows LLVM manifest", t => {
    const runnerTemp = tempDir(t), incoming = path.join(runnerTemp, "incoming"),
      manifestFile = path.join(incoming, "native-windows-llvm-state-ci-123456-2-audited.json"), runDeadline = epoch(7200);
    writeJson(manifestFile, { version: 1, runDeadlineEpoch: runDeadline });
    const environment = { RUNNER_TEMP: runnerTemp, ...pinEnvironment(), MOM_NATIVE_WINDOWS_LLVM_STATE_MANIFEST_SHA256: fileHash(manifestFile) },
      job = hostJob.admitHostJob(environment);
    assert.equal(job.deadlines.runEpoch, Number(runDeadline));
    assert.equal(job.deadlines.jobEpoch, Number(environment.MOM_CI_DEADLINE_EPOCH));
    assert.equal(job.environment.MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH, runDeadline);
    assert.equal(job.manifestSha256, environment.MOM_NATIVE_WINDOWS_LLVM_STATE_MANIFEST_SHA256);
    assert.throws(() => hostJob.admitHostJob({ ...environment, MOM_NATIVE_WINDOWS_LLVM_STATE_MANIFEST_SHA256: "f".repeat(64) }),
      /differs from its external SHA-256 pin/);
    writeJson(manifestFile, { version: 1, runDeadlineEpoch: epoch(-10) });
    assert.throws(() => hostJob.admitHostJob({ ...environment, MOM_NATIVE_WINDOWS_LLVM_STATE_MANIFEST_SHA256: fileHash(manifestFile) }),
      /expired or exceeds eight hours/);
  });

  test("the build command fails closed on a malformed external pin before any work or output", t => {
    const directory = tempDir(t), { output, summary } = writeFiles(directory, { output: "sentinel\n", summary: "summary\n" });
    const environment = { ...process.env, MOM_NATIVE_WINDOWS_LLVM_STATE_BUNDLE_SHA256: "not-a-digest", GITHUB_OUTPUT: output,
        GITHUB_STEP_SUMMARY: summary, MOM_NATIVE_CI_SUFFIX: "ci-123456-2", RUNNER_TEMP: directory },
      result = runNode("scripts/ci/windows-host.js", [ "build" ], { env: environment, timeout: 10_000 });
    assert.equal(result.status, 1);
    assert.match(result.stderr, /^\[native-ci\] Missing or malformed WINDOWS_STATE_BUNDLE pin$/m);
    assert.equal(fs.readFileSync(output, "utf8"), "sentinel\n");
    assert.equal(fs.readFileSync(summary, "utf8"), "summary\n");
    assert.deepEqual(fs.readdirSync(directory).sort(), [ "output", "summary" ]);
  });

  test("the pinned manifest reader returns exactly the hashed bounded bytes", t => {
    const directory = tempDir(t), bytes = Buffer.from(JSON.stringify({ fixture: true }) + "\n");
    const file = writeFile(path.join(directory, "manifest.json"), bytes, { flag: "wx" });
    const pin = fileHash(file), admitted = hostJob.pinnedManifest(file, pin, 1024);
    assert.ok(admitted.bytes.equals(bytes));
    assert.equal(admitted.sha256, pin);
    assert.throws(() => hostJob.pinnedManifest(file, "f".repeat(64), 1024), /differs from its external SHA-256 pin/);
    assert.throws(() => hostJob.pinnedManifest(file, pin, 1), /bounded canonical regular file/);
    assert.throws(() => hostJob.pinnedManifest(file, pin, 2 << 20), /pin or byte bound is invalid/);
    const alias = path.join(directory, "alias.json");
    fs.linkSync(file, alias);
    assert.throws(() => hostJob.pinnedManifest(file, pin, 1024), /bounded canonical regular file/);
  });

  test("restore unpacks Linux LLVM tools only after pin admission into their fresh configure-time root", t => {
    const { suffix } = uniqueRun(), runnerTemp = tempDir(t, "/var/tmp"),
      context = { suffix, runnerTemp, sdkName: "mom-native-llvm21-sdk-" + suffix, deadlineMs: Date.now() + 600_000 },
      rootName = "native-linux-llvm-tools-" + suffix, sourceBase = path.join(runnerTemp, "fixture-input"),
      archive = path.join(runnerTemp, rootName + ".tar"),
      toolsRoot = path.join(runnerTemp, "linux-llvm-tools-extracted-" + suffix),
      pin = packTarFixture(archive, sourceBase, rootName, { "bin/clang-tblgen": "fixture clang-tblgen\n" }).sha256;
    assert.throws(() => hostJob.restore(context, archive, "f".repeat(64), [ rootName ], toolsRoot, 1024, 25 * 60 * 1000, true),
      /differs from its external SHA-256 pin/);
    assert.equal(fs.existsSync(toolsRoot), false, "a wrong pin must not create the extraction root");
    const wrongBase = path.join(runnerTemp, "alternate-linux-llvm-tools-root");
    assert.throws(() => hostJob.restore(context, archive, pin, [ rootName ], wrongBase, 1024, 25 * 60 * 1000, true), /fresh exact same-run extraction root/);
    assert.equal(fs.existsSync(wrongBase), false);
    const wrongRootName = "alternate-linux-llvm-tools-" + suffix, wrongArchive = path.join(runnerTemp, wrongRootName + ".tar"),
      wrongPin = packTarFixture(wrongArchive, sourceBase, wrongRootName, { "bin/clang-tblgen": "wrong root\n" }).sha256;
    assert.throws(() => hostJob.restore(context, wrongArchive, wrongPin, [ wrongRootName ], toolsRoot, 1024, 25 * 60 * 1000, true),
      /fresh exact same-run extraction root/);
    assert.equal(fs.existsSync(toolsRoot), false);
    fs.mkdirSync(toolsRoot, { mode: 0o700 });
    const sentinel = writeFile(path.join(toolsRoot, "sentinel"), "preserve\n");
    assert.throws(() => hostJob.restore(context, archive, pin, [ rootName ], toolsRoot, 1024, 25 * 60 * 1000, true), /fresh exact/);
    assert.equal(fs.readFileSync(sentinel, "utf8"), "preserve\n");
    assert.equal(fs.existsSync(path.join(toolsRoot, rootName)), false);
    fs.rmSync(toolsRoot, { recursive: true, force: true });
    assert.throws(() => hostJob.restore(context, archive, pin, [ rootName ], toolsRoot, 4, 25 * 60 * 1000, true), /expanded-size bound/);
    const restored = hostJob.restore(context, archive, pin, [ rootName ], toolsRoot, 1024, 25 * 60 * 1000, true);
    assert.equal(restored.expandedBytes, Buffer.byteLength("fixture clang-tblgen\n"));
    assert.equal(fs.readFileSync(path.join(toolsRoot, rootName, "bin", "clang-tblgen"), "utf8"), "fixture clang-tblgen\n");
  });

  test("restore returns the HIP header transport to its exported absolute /tmp root", t => {
    const { suffix } = uniqueRun(), runnerTemp = tempDir(t, "/var/tmp"), hipName = "native-rocm-hip-headers-" + suffix,
      context = { suffix, runnerTemp, sdkName: "mom-native-llvm21-sdk-" + suffix, deadlineMs: Date.now() + 600_000 },
      archive = path.join(runnerTemp, hipName + ".tar"),
      pin = packTarFixture(archive, path.join(runnerTemp, "fixture-input"), hipName, { marker: "headers" }).sha256;
    t.after(() => fs.rmSync(path.join("/tmp", hipName), { recursive: true, force: true }));
    hostJob.restore(context, archive, pin, [ hipName ], "/tmp", 128 * 1024 ** 2);
    assert.equal(fs.readFileSync(path.join("/tmp", hipName, "marker"), "utf8"), "headers");
    assert.throws(() => hostJob.restore({ ...context, deadlineMs: Date.now() + 30_000 }, archive, pin, [ hipName ], "/tmp", 1024),
      /job deadline exhausted/);
  });

  test("the verified bare CLR input yields the clean ordinary checkout required by HIPRTC admission", t => {
    const directory = tempDir(t), bare = path.join(directory, "clr.git"),
      checkout = path.join(directory, "checkout"), deadlineMs = Date.now() + 600_000,
      { revision, runGit } = initGitRepo(path.join(directory, "source"),
        { "hipamd/source.txt": "hipamd\n", "rocclr/source.txt": "rocclr\n" }, { bare });
    assert.equal(runGit([ "-C", bare, "rev-parse", "--is-bare-repository" ]), "true");
    assert.throws(() => hostJob.checkoutPinnedSource(deadlineMs, bare, path.join(directory, "missing"), "0".repeat(40)), /HIPRTC source preparation failed/);
    assert.equal(fs.existsSync(path.join(directory, "missing")), false);
    hostJob.checkoutPinnedSource(deadlineMs, bare, checkout, revision);
    assert.equal(runGit([ "-C", checkout, "rev-parse", "HEAD" ]), revision);
    assert.equal(runGit([ "-C", checkout, "rev-parse", "--is-inside-work-tree" ]), "true");
    assert.equal(runGit([ "-C", checkout, "status", "--porcelain=v1", "--untracked-files=all", "--", "hipamd", "rocclr" ]), "");
  });

  test("seal re-admits, packs and rechecks an exact host-component fixture as the only artifact", t => {
    const { suffix } = uniqueRun(), root = path.join("/tmp", "native-windows-host-component-" + suffix), name = path.basename(root),
      runnerTemp = tempDir(t, "/var/tmp"), output = writeFile(path.join(runnerTemp, "output"), ""), jobDeadlineEpoch = Number(epoch(600));
    assert.equal(fs.existsSync(root), false, "fixture root must be fresh");
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    windowsHostComponentFixture(root);
    assert.throws(() => hostJob.sealHostComponent({ suffix, runnerTemp, jobDeadlineEpoch: Number(epoch(20)), outputFile: output }),
      /inherited job deadline are invalid/);
    const sealed = hostJob.sealHostComponent({ suffix, runnerTemp, jobDeadlineEpoch, outputFile: output }),
      archive = path.join(runnerTemp, name + ".tar"),
      rows = Object.fromEntries(fs.readFileSync(output, "utf8").trim().split(/\r?\n/).map(line => line.split("=")));
    assert.equal(sealed.archive, archive);
    assert.equal(rows["artifact_name"], name + ".tar");
    assert.equal(rows["bundle_sha256"], fileHash(archive));
    assert.equal(rows["manifest_sha256"], fileHash(path.join(root, "component.json")));
    const members = ci.listState(archive, [ name ]).map(member => member.replace(/\/$/, "")).sort();
    assert.ok(members.includes(name + "/component.json"));
    assert.ok(ci.tarExpandedBytes(archive, members.length) > 0);
    const before = fs.readFileSync(output, "utf8");
    assert.throws(() => hostJob.sealHostComponent({ suffix, runnerTemp, jobDeadlineEpoch, outputFile: output }),
      /differs from its fresh build-only manifest before sealing/);
    assert.equal(fs.readFileSync(output, "utf8"), before, "a second seal must not overwrite or re-publish outputs");
  });
});

const pinNames = [
  "SOURCE_BUNDLE", "DPCPP_BUNDLE", "DPCPP_MANIFEST", "TOOLS_BUNDLE", "TOOLS_HANDOFF",
  "IO_BUNDLE", "IO_HANDOFF", "HERMES_BUNDLE", "HERMES_HANDOFF", "LINUX_HERMES_BUNDLE",
].map(key => `MOM_NATIVE_WINDOWS_DPCPP_STATIC_${key}_SHA256`);

/** Valid preflight environment with every external pin present and a deadline 900 s after now. */
function preflightEnv(now) {
  return { ...Object.fromEntries(pinNames.map(name => [ name, "a".repeat(64) ])),
    RUNNER_TEMP: "/runner/temp", MOM_NATIVE_CI_SUFFIX: "ci-20261109-1", MOM_CI_DEADLINE_EPOCH: String(now + 900) };
}

/** Stage a fresh same-run component under /tmp plus a private runner temp with an empty GITHUB_OUTPUT. */
function sealFixture(t) {
  const f = fixture(t), suffix = `ci-${Date.now()}${process.pid}-1`, name = "native-windows-dpcpp-static-" + suffix,
    root = path.join("/tmp", name), runnerTemp = plainTempDir(t, "mom-windows-dpcpp-runner-", "/var/tmp"),
    archive = path.join(runnerTemp, name + ".tar"), output = path.join(runnerTemp, "github-output");
  assert.equal(fs.existsSync(root), false);
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  stageWindowsDpcppComponent(f.links, { path: "/original/adapter-receipt.json", sha256: "1".repeat(64) }, root);
  fs.writeFileSync(output, "", { flag: "wx" });
  const env = { RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix, GITHUB_OUTPUT: output,
    MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_SHA256: fileHash(path.join(root, "component.json")),
    MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_ROOT: root };
  return { f, name, root, archive, output, env };
}

test.describe("Windows original static DPC++ job script", { skip: process.platform !== "linux" && "Linux-hosted Windows build job harness" }, () => {
  test("preflight accepts the job deadline and derives the host-SDK paths and deadline", () => {
    const now = Math.floor(Date.now() / 1000), { deadline, pins, hostSdk } = jobEnvironment(preflightEnv(now), now);
    assert.equal(deadline, now + 900); assert.equal(pins.linuxHermes, "a".repeat(64));
    assert.deepEqual(hostSdk, {
      MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH: String(now + 900),
      MOM_NATIVE_WINDOWS_HOST_SDK_WORK_ROOT: "/runner/temp/mom-native-windows-host-sdk-ci-20261109-1",
      MOM_NATIVE_WINDOWS_HOST_SDK_ARCHIVE_DIR: "/runner/temp/mom-native-windows-host-sdk-ci-20261109-1/archives",
      MOM_NATIVE_WINDOWS_HOST_SDK_OUTPUT_DIR: "/runner/temp/mom-native-windows-host-sdk-ci-20261109-1/native-windows-host-sdk-ci-20261109-1",
      MOM_NATIVE_WINDOWS_HOST_SDK_METADATA_TAR: "/runner/temp/native-windows-host-sdk-ci-20261109-1-metadata.tar",
    });
  });

  test("preflight rejects malformed, expired and too-short deadlines and every missing or malformed pin", () => {
    const now = Math.floor(Date.now() / 1000), good = preflightEnv(now);
    const checkDeadline = epoch => jobEnvironment({ ...good, MOM_CI_DEADLINE_EPOCH: epoch }, now);
    assertThrowsEach(checkDeadline, [ "", "12345", String(now + 900) + "0", "abcdefghij" ], /MOM_CI_DEADLINE_EPOCH aggregate deadline is invalid/);
    assertThrowsEach(checkDeadline, [ String(now), String(now - 60) ], /expired/);
    assert.throws(() => checkDeadline(String(now + 119)), /Insufficient time/);
    for (const name of pinNames) {
      assertRows([ "bad", "A".repeat(64), undefined ], (value) =>
        assert.throws(() => jobEnvironment({ ...good, [name]: value }, now), /SHA-256 pin/, name));
    }
    assert.throws(() => jobEnvironment({ ...good, RUNNER_TEMP: undefined }, now), /RUNNER_TEMP/);
  });

  test("the CLI preflight exits non-zero with a native-ci message on a bad pin and rejects unknown commands", () => {
    const now = Math.floor(Date.now() / 1000), base = { ...process.env, ...preflightEnv(now) };
    const accepted = runNode("scripts/ci/windows-dpcpp.js", [ "preflight" ], { env: base });
    assert.equal(accepted.status, 0, accepted.stderr || accepted.stdout);
    const rejected = runNode("scripts/ci/windows-dpcpp.js", [ "preflight" ], { env: { ...base, MOM_NATIVE_WINDOWS_DPCPP_STATIC_SOURCE_BUNDLE_SHA256: "bad" }});
    assert.equal(rejected.status, 1); assert.match(rejected.stderr, /^\[native-ci\] Missing or malformed external/m);
    const unknown = runNode("scripts/ci/windows-dpcpp.js", [ "publish" ], { env: base });
    assert.equal(unknown.status, 1); assert.match(unknown.stderr, /^\[native-ci\] Usage:/m);
  });

  test("seal produces and revalidates a transport tar from a structural fixture", t => {
    const { name, root, archive, output, env } = sealFixture(t), before = windowsDpcppComponentInputs(root);
    sealComponent(env);
    const values = Object.fromEntries(fs.readFileSync(output, "utf8").trim().split("\n").map(line => line.split("=")));
    assert.equal(values.bundle_sha256, fileHash(archive)); assert.equal(values.component_manifest_sha256, before.files[path.join(root, "component.json")]);
    assert.equal(values.artifact_name, name + ".tar");
    const members = ci.listState(archive, [ name ]).map(file => file.replace(/\/$/, "")).sort(),
      metadata = readJson(path.join(root, "component.json")),
      rows = [ ...metadata.link.libraries, ...metadata.link.wholeArchives, ...metadata.link.objects ],
      expected = [ name, name + "/component.json", name + "/lib", name + "/objects", ...rows.map(row => name + "/" + row) ].sort();
    assert.deepEqual(members, expected);
  });

  fixtureTest("seal rejects a redirected root without creating an artifact or output", sealFixture, ({ f, archive, output, env }) => {
    assert.throws(() => sealComponent({ ...env, MOM_NATIVE_WINDOWS_DPCPP_STATIC_COMPONENT_ROOT: path.join(f.root, "redirected") }),
      /fresh same-run seal paths/);
    assert.equal(fs.existsSync(archive), false); assert.equal(fs.readFileSync(output, "utf8"), "");
  });

  test("seal rejects a substituted adapter receipt pin after the build step", t => {
    const { root, archive, output, env } = sealFixture(t), receipt = path.join(root, "component.json"), r = readJson(receipt);
    r.producer.sha256 = "2".repeat(64);
    fs.writeFileSync(receipt, JSON.stringify(r));
    assert.throws(() => sealComponent(env), /fresh same-run seal paths/);
    assert.equal(fs.existsSync(archive), false); assert.equal(fs.readFileSync(output, "utf8"), "");
  });

  fixtureTest("seal refuses an existing run-attempt archive without overwriting it", sealFixture, ({ archive, output, env }) => {
    fs.writeFileSync(archive, "stale\n", { flag: "wx" });
    assert.throws(() => sealComponent(env), /fresh same-run seal paths/);
    assert.equal(fs.readFileSync(archive, "utf8"), "stale\n"); assert.equal(fs.readFileSync(output, "utf8"), "");
  });
});

{
  const { tempDir } = require("./common/host-test");
  const readRepo = rel => fs.readFileSync(path.join(repo, rel), "utf8");
  const wrapper = readRepo("scripts/ci/prepare-native-windows-ci.ps1");
  const helper = readRepo("scripts/native-windows-tools.ps1");
  const installer = readRepo("scripts/install-dev.ps1");
  const shellInstaller = readRepo("scripts/install-dev.sh");

  function sliceBetween(source, startMarker, endMarker) {
    const start = source.indexOf(startMarker);
    const end = endMarker ? source.indexOf(endMarker, start) : source.length;
    assert.ok(start >= 0 && end > start, `Missing block: ${startMarker}`);
    return source.slice(start, end);
  }

  function runPsFunctions(scriptRelPath, fnNames, body, timeout = 30000) {
    const file = psQuote(path.join(repo, scriptRelPath)), names = fnNames.map(psQuote).join(", ");
    const script = `$ErrorActionPreference = 'Stop'; $tokens = $null; $errs = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(${file}, [ref]$tokens, [ref]$errs)
if ($errs.Count) { throw ('Parse failed: ' + (($errs | ForEach-Object { $_.Message }) -join '; ')) }
foreach ($name in @(${names})) {
  $fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
  if (-not $fn) { throw "Function not found: $name" }
  . ([scriptblock]::Create($fn.Extent.Text))
}
${body}`;
    const result = spawnSync("powershell.exe", [
      "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", Buffer.from(script, "utf16le").toString("base64"),
    ], { encoding: "utf8", timeout, windowsHide: true });
    assert.equal(result.error, undefined, result.error?.message);
    assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
  }

  describe("Windows native CI tool preparation", () => {
    test("pins exact native Node admission and setup-action workspace basename contract", () => {
      const node = sliceBetween(helper, "function Get-MomNativeBuildNode", "function Resolve-Application");
      for (const pattern of [
        /Resolve-RequiredFile 'C:\\Program Files\\nodejs\\node\.exe' 'pinned Node\.js'/,
        /@\(& \$nodePath --version 2>\$null\)/, /\$nodeExitCode -ne 0/, /-cne 'v24\.15\.0'/, /return \$nodePath/,
      ]) { assert.match(node, pattern); }
      const version = /-cne '(v[0-9.]+)'/.exec(node)?.[1];
      const installNode = /^NODE_VERSION=\$\{MOM_NODE_VERSION-([^}]+)\}$/m.exec(shellInstaller)?.[1];
      assert.equal(version, "v" + installNode);

      const workspaceGuard = /\[\[ ! \$\{WORKSPACE##\*\/\} =~ (.*?) \]\]/.exec(shellInstaller);
      const value = /\bMOM_DEV_WORKSPACE="([^"]+)"/.exec(readRepo(".github/actions/setup/action.yml"))?.[1];
      assert.ok(workspaceGuard?.[1] && value);
      assert.match(path.posix.basename(value), new RegExp(workspaceGuard[1]));
    });

    test("loads x64 VC setup before role dispatch and returns exact Core, I/O, and Hermes tool maps", () => {
      assertMatches(wrapper, [ /scripts\\native-windows-tools\.ps1/, /Get-MomNativeWindowsBuildTools -Role \$Role/ ]);
      assert.doesNotMatch(wrapper, /function\s+(?:Resolve-RequiredFile|Get-OneApiCompiler|Get-NativePerl|Get-VisualStudioRoot)/);
      assert.match(helper, /ValidateSet\('core', 'io', 'hermes'\)/);
      const importFile = helper.indexOf("'import-vcvars.ps1'"), getter = helper.indexOf("function Get-MomNativeWindowsBuildTools");
      const importCall = helper.indexOf("Import-MomVcVars64", getter), roleSwitch = helper.indexOf("switch ($Role)", getter);
      assert.ok(importFile >= 0 && importFile < getter && importCall > getter && importCall < roleSwitch);
      assert.match(helper, /vswhere and vcvars64 selected different Visual Studio installations/);
      assert.doesNotMatch(helper, /\.github[\\/]/);

      const core = sliceBetween(helper, "    'core' {", "    'io' {"), coreDispatch = sliceBetween(wrapper, "  'core' {", "  'io' {");
      for (const key of [ "nodeGyp", "msbuild", "dumpbin", "python", "compiler" ]) { assert.match(core, new RegExp(`\\b${key}\\s*=`)); }
      for (const pattern of [ /Resolve-Application 'npm\.cmd'/, /'node_modules\\node-gyp\\bin\\node-gyp\.js'/, /'C:\\Tools\\mom\\python-3\.12\.10\\python\.exe'/ ]) {
        assert.match(core, pattern);
      }
      assert.match(helper, /Microsoft\.VisualStudio\.Component\.Windows11SDK\.26100/);
      assert.match(helper, /Microsoft\.VisualStudio\.Component\.VC\.CMake\.Project/);
      assertRows([ "NODE_GYP", "MSBUILD", "DUMPBIN", "PYTHON", "COMPILER" ], (name) =>
        assert.match(coreDispatch, new RegExp(`MOM_NATIVE_WINDOWS_CORE_${name} = \\$tools\\.`)));
      assert.match(coreDispatch, /Invoke-NativeStage 'windows-native-core'/);
      assert.doesNotMatch(core, /perl|ninja|cmake/i);

      const io = sliceBetween(helper, "    'io' {", "    'hermes' {"), hermes = sliceBetween(helper, "    'hermes' {");
      const ioDispatch = sliceBetween(wrapper, "  'io' {", "  'hermes' {"), hermesDispatch = sliceBetween(wrapper, "  'hermes' {");
      assert.match(io, /openssl = \[ordered\]@\{/);
      for (const key of [ "cmake", "cc", "ninja", "ar", "link", "make", "perl", "rc", "tar" ]) { assert.match(io, new RegExp(`\\b${key}\\s*=`)); }
      assert.match(ioDispatch, /ConvertTo-Json -Compress -Depth 4[\s\S]*Invoke-NativeStage 'windows-controller-io'/);
      for (const key of [ "git", "cmake", "cc", "cxx", "ninja" ]) { assert.match(hermes, new RegExp(`\\b${key}\\s*=`)); }
      assert.match(hermes, /cxx = \$compiler/);
      assert.match(hermesDispatch, /ConvertTo-Json -Compress -Depth 3[\s\S]*Invoke-NativeStage 'windows-controller-hermes'/);
    });

    test("enforces offline tool resolution, canonical paths, Intel 2026.2, and native Strawberry Perl", () => {
      assert.doesNotMatch(helper, /\b(?:Invoke-WebRequest|Invoke-RestMethod|winget|choco|Install-Package|npm\s+install)\b/i);
      assert.doesNotMatch(helper, /Git\\usr\\bin\\perl|msys[^\r\n]*perl/i);

      const intel = sliceBetween(helper, "function Get-OneApiCompiler", "function Get-NativePerl");
      const perl = sliceBetween(helper, "function Get-NativePerl", "function Get-VcTool");
      const resolver = sliceBetween(helper, "function Resolve-RequiredFile", "function Resolve-Application");
      for (const pattern of [ /VersionInfo\.ProductVersion/, /\^2026\\\.2/, /OrdinalIgnoreCase/, /Split-Path -Parent \(Split-Path -Parent \$compiler\)/ ]) {
        assert.match(intel, pattern);
      }
      assert.ok(intel.indexOf("Resolve-RequiredFile") < intel.indexOf("VersionInfo.ProductVersion") &&
        intel.indexOf("VersionInfo.ProductVersion") < intel.indexOf("lib\\libircmt.lib") &&
        intel.indexOf("lib\\libircmt.lib") < intel.indexOf("$env:LIB ="));

      for (const pattern of [
        /MOM_NATIVE_PERL_ROOT/, /'C:\\Strawberry'/, /Join-Path \$perlBin 'perl\.exe'/,
        /if \(\$exitCode -ne 0 -or \(\[string\]::Join\('', \$reported\)\)\.Trim\(\) -cne 'MSWin32'\)/,
        /throw 'Selected Perl is not a working native Windows/, /finally \{\s*\$env:Path = \$oldPath\s*\}/,
      ]) { assert.match(perl, pattern); }

      for (const pattern of [
        /\$nodePath = 'C:\\Program Files\\nodejs\\node\.exe'/, /realpathSync\.native\(process\.argv\[2\]\)/, /'node:fs' \$fullPath/,
        /\$nodeExit -ne 0 -or \$resolvedRows\.Count -ne 1/, /\$canonicalPath\.Length -gt 4096/,
        /\$canonicalPath -match '\[\\x00-\\x1F\\x7F\]'/, /\[IO\.Path\]::IsPathRooted\(\$canonicalPath\)/, /canonicalize \$\(\$Name\):/,
      ]) { assert.match(resolver, pattern); }
      assert.doesNotMatch(resolver, /"\$Name:/);
    });

    test("checks all six base readiness gates and buffers Python output before exit-code inspection", () => {
      const checks = sliceBetween(installer, "function Get-BaseMissingComponents", "function Test-Component");
      assertRows([ "Test-VsBuildTools", "Test-Python", "Test-Git", "cmake.exe", "ninja.exe", "7z.exe" ], (name) =>
        assert.ok(checks.includes(name), name));
      const base = sliceBetween(installer, "function Test-Component", "if ($ValidateOnly)");
      assert.match(base, /base\s*\{\s*return\s*\(@\(Get-BaseMissingComponents\)\.Count\s*-eq\s*0\)\s*\}/);
      assert.match(installer, /dev component base missing checks:/);
      assert.match(installer, /Installed component failed validation: base \(missing checks:/);

      const python = sliceBetween(installer, "function Test-Python", "function Test-Git");
      assertMatches(python, [ /\$output = @\(& \$python --version 2>&1\)/, /\$exitCode = \$LASTEXITCODE/ ]);
      assert.ok(python.indexOf("$exitCode = $LASTEXITCODE") < python.indexOf("$output[0].ToString()"));
      assert.doesNotMatch(python, /Select-Object\s+-First/);
      assertMatches(python, [ /\$exitCode -eq 0/, /\$reported -eq "Python \$pythonVersion"/ ]);
    });

    test("Test-Python waits for a delayed native version probe to finish", { skip: process.platform !== "win32" }, () => {
      const pythonVersion = /^\$pythonVersion = '([^']+)'$/m.exec(installer)?.[1];
      assert.ok(pythonVersion);
      runPsFunctions("scripts/install-dev.ps1", [ "Test-Python" ], `
$tempRoot = Join-Path ([IO.Path]::GetTempPath()) ('mom-python-readiness-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempRoot | Out-Null
$script:pythonRoot = $tempRoot; $script:pythonVersion = ${psQuote(pythonVersion)}
$env:MOM_TEST_PYTHON_MARKER = Join-Path $tempRoot 'completed.marker'
$source = @'
using System; using System.IO; using System.Threading;
public static class DelayedPythonVersionFixture {
  public static void Main() {
    Console.WriteLine(${JSON.stringify(`Python ${pythonVersion}`)}); Console.Out.Flush();
    Thread.Sleep(750); File.WriteAllText(Environment.GetEnvironmentVariable("MOM_TEST_PYTHON_MARKER"), "complete");
  }
}
'@
try {
  Add-Type -TypeDefinition $source -Language CSharp -OutputType ConsoleApplication -OutputAssembly (Join-Path $tempRoot 'python.exe')
  if (-not (Test-Python)) { throw 'Delayed Python version fixture failed readiness' }
  if (-not (Test-Path -LiteralPath $env:MOM_TEST_PYTHON_MARKER -PathType Leaf)) { throw 'Returned before completion' }
  if ((Get-Content -LiteralPath $env:MOM_TEST_PYTHON_MARKER -Raw) -cne 'complete') { throw 'Unexpected completion data' }
} finally {
  Remove-Item Env:MOM_TEST_PYTHON_MARKER -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}`);
    });

    test("PowerShell base readiness names each failed check without invoking installers", { skip: process.platform !== "win32" }, () => {
      runPsFunctions("scripts/install-dev.ps1", [ "Get-BaseMissingComponents" ], `
$script:ready = @{}
function Test-VsBuildTools { return [bool]$script:ready['visual-studio-build-tools'] }
function Test-Python { return [bool]$script:ready['python'] }
function Test-Git { return [bool]$script:ready['git'] }
function Get-Command { [CmdletBinding()] param([string]$Name) if ($script:ready[$Name]) { return [pscustomobject]@{ Name = $Name } } return $null }
$required = @('visual-studio-build-tools','python','git','cmake.exe','ninja.exe','7z.exe')
foreach ($missing in $required) {
  $script:ready = @{}; foreach ($n in $required) { $script:ready[$n] = ($n -cne $missing) }
  $actual = @(Get-BaseMissingComponents)
  if ($actual.Count -ne 1 -or $actual[0] -cne $missing) { throw "Incorrect missing-check report for $missing" }
}
$script:ready = @{}; foreach ($n in $required) { $script:ready[$n] = $true }
if (@(Get-BaseMissingComponents).Count -ne 0) { throw 'Ready base checks reported a missing dependency' }`, 15000);
    });

    test("PowerShell tool resolver returns the canonical target of a directory junction", { skip: process.platform !== "win32" }, t => {
      const tempRoot = tempDir(t, "mom-native-ci-realpath-");
      const files = writeFiles(tempRoot, {
        "compiler/2026.2/bin/icx-cl.exe": "fixture executable path only\n",
        "compiler/2026.2/lib/libircmt.lib": "fixture Intel runtime library\n",
        "other-compiler-runtime/libircmt.lib": "redirected fixture library\n",
      });
      const aliasDir = path.join(tempRoot, "compiler/latest");
      fs.symlinkSync(path.join(tempRoot, "compiler/2026.2"), aliasDir, "junction");
      const targetFile = files["compiler/2026.2/bin/icx-cl.exe"], runtimeFile = files["compiler/2026.2/lib/libircmt.lib"];
      const expected = fs.realpathSync.native(targetFile), expectedLibDir = path.dirname(fs.realpathSync.native(runtimeFile));

      runPsFunctions("scripts/native-windows-tools.ps1", [ "Resolve-RequiredFile", "Get-OneApiCompiler" ], `
$script:productVersion = '2026.2.0.661'; $script:expectedCompiler = ${psQuote(expected)}
function Get-Item { [CmdletBinding()] param([string]$LiteralPath)
  if ($LiteralPath -cne $script:expectedCompiler) { throw "Unexpected version lookup path: $LiteralPath" }
  return [pscustomobject]@{ VersionInfo = [pscustomobject]@{ ProductVersion = $script:productVersion } }
}
$env:ONEAPI_ROOT = ${psQuote(tempRoot)}
if ((Resolve-RequiredFile ${psQuote(path.join(aliasDir, "bin/icx-cl.exe"))} 'fixture compiler') -cne ${psQuote(expected)}) { throw 'Junction not canonicalized' }
$rejected = $false; try { $null = Resolve-RequiredFile ${psQuote(path.join(aliasDir, "bin/missing.exe"))} 'missing fixture' } catch { $rejected = $true }
if (-not $rejected) { throw 'Missing target behind junction accepted' }
$runtimeLibraryDir = ${psQuote(expectedLibDir)}
$env:LIB = "C:\\VS\\lib;$($runtimeLibraryDir.ToUpperInvariant());C:\\SDK\\lib;$runtimeLibraryDir"
if ((Get-OneApiCompiler) -cne ${psQuote(expected)}) { throw 'Wrong compiler selected' }
$libEntries = @($env:LIB -split ';')
if ($libEntries.Count -ne 3 -or $libEntries[0] -ine $runtimeLibraryDir -or $libEntries[1] -cne 'C:\\VS\\lib' -or $libEntries[2] -cne 'C:\\SDK\\lib') {
  throw "Intel runtime LIB path was not prepended once: $($env:LIB)"
}
$beforeRepeat = $env:LIB; $null = Get-OneApiCompiler
if ($env:LIB -cne $beforeRepeat) { throw 'Repeated compiler resolution duplicated LIB' }
function Assert-CompilerFailurePreservesLib([string]$Message) {
  $before = $env:LIB; $failed = $false; try { $null = Get-OneApiCompiler } catch { $failed = $true }
  if (-not $failed -or $env:LIB -cne $before) { throw $Message }
}
$env:LIB = 'C:\\KeepOne;C:\\KeepTwo'; Remove-Item -LiteralPath ${psQuote(runtimeFile)}
Assert-CompilerFailurePreservesLib 'Missing Intel runtime library accepted or mutated LIB'
Set-Content -LiteralPath ${psQuote(runtimeFile)} -Value 'fixture Intel runtime library' -NoNewline
$script:productVersion = '2025.1.0'; Assert-CompilerFailurePreservesLib 'Mismatched Intel version accepted or mutated LIB'
$script:productVersion = '2026.2.0.661'
$compilerRoot = Split-Path -Parent (Split-Path -Parent $script:expectedCompiler)
$runtimePath = Join-Path $compilerRoot 'lib'; Move-Item -LiteralPath $runtimePath -Destination (Join-Path $compilerRoot 'lib.saved')
New-Item -ItemType Junction -Path $runtimePath -Target ${psQuote(path.join(tempRoot, "other-compiler-runtime"))} | Out-Null
$env:LIB = 'C:\\KeepBeforeRedirect'; Assert-CompilerFailurePreservesLib 'Redirected Intel runtime accepted or mutated LIB'`);
    });
  });
}

const { windowsLlvmCiJobPlan, windowsLlvmCiJobPreflight, windowsLlvmDescriptorProducerPins, verifyWindowsLlvmPrefix,
  sealWindowsLlvm, hostSdkDeadline, packWindowsNativeLlvmState, restoreWindowsNativeLlvmState } = ci_1;
const { fileHash: fileHash_1 } = require("../scripts/build-source-inputs");
const { archiveName } = require("../scripts/native-llvm-sdk");

let fixtureSequence = 0;

function fixture_2(t, nowMs = Date.now()) {
  const runnerTemp = fs.realpathSync(baseTempDir(t, "mom-windows-llvm-job-"));
  const suffix = `ci-${nowMs}${String(++fixtureSequence).padStart(4, "0")}-1`;
  const runDeadlineEpoch = String(Math.ceil((nowMs + 7 * 60 * 60 * 1000) / 1000));
  const jobDeadlineEpoch = String(Math.ceil((nowMs + 55 * 60 * 1000) / 1000));
  const outputFile = writeFile(path.join(runnerTemp, "github-output"), "");
  const summaryFile = writeFile(path.join(runnerTemp, "github-summary"), "");
  const environmentFile = writeFile(path.join(runnerTemp, "github-env"), "");
  const toolsBytes = Buffer.from("small tools archive fixture\n"), hermesBytes = Buffer.from("small Hermes archive fixture\n");
  const environment = {
    RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix, GITHUB_JOB: "windows_llvm", MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2",
    MOM_NATIVE_WINDOWS_LLVM_DIR: `/tmp/mom-native-windows-llvm21-${suffix}`,
    MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(runnerTemp, `mom-native-windows-llvm21-descriptor-${suffix}`),
    MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: runDeadlineEpoch, MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: jobDeadlineEpoch,
    MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256: sha256(toolsBytes), MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256: "1".repeat(64),
    MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256: sha256(hermesBytes), MOM_NATIVE_WINDOWS_LLVM_HERMES_HANDOFF_SHA256: "2".repeat(64),
    GITHUB_OUTPUT: outputFile, GITHUB_STEP_SUMMARY: summaryFile, GITHUB_ENV: environmentFile,
  };
  const plan = (stage, overrides = {}, at = undefined) => windowsLlvmCiJobPlan(stage, { ...environment, ...overrides }, "linux", "x64", at);
  const preflightConfigure = (overrides = {}) => windowsLlvmCiJobPreflight("configure", { ...environment, ...overrides }, "linux", "x64");
  const configure = plan("configure", {}, nowMs);
  writeFile(configure.incomingToolsArchive, toolsBytes, { flag: "wx" });
  writeFile(configure.incomingHermesArchive, hermesBytes, { flag: "wx" });
  t.after(() => fs.rmSync(configure.stateRoot, { recursive: true, force: true }));
  return { runnerTemp, suffix, runDeadlineEpoch, outputFile, summaryFile, environment, configure, plan, preflightConfigure };
}

test.describe("Windows LLVM CI phase job plan", { skip: process.platform !== "linux" }, () => {
  test("maps only the maintained configure, builder, and audit order to distinct job identities", t => {
    const f = fixture_2(t), names = [ "configure", "llvm-amdgpu", "llvm-mid", "clang", "lld", "audit" ];
    const plans = names.map(stage => f.plan(stage));
    assert.deepEqual(require("../scripts/ci/windows-llvm").phases, names);
    assert.deepEqual(plans.map(r => r.stage), names);
    assert.deepEqual(plans.map(r => r.builderPhases), [[], [ "llvm-amdgpu" ], [ "llvm-nvptx", "llvm-x86", "llvm-core" ], [ "clang" ], [ "lld" ], []]);
    assert.equal(new Set(plans.map(r => r.stateRoot)).size, 1);
    assert.ok(plans.every(r => r.archive === path.join(f.runnerTemp, `native-windows-llvm-state-${f.suffix}-audited.tar`) &&
      r.manifest === path.join(f.runnerTemp, `native-windows-llvm-state-${f.suffix}-audited.json`)));
    assert.deepEqual(plans.map(r => r.jobId), names.map(name => "windows_llvm_" + name));
    assertThrowsEach(f.plan, [ "llvm-nvptx", "llvm-x86", "llvm-core", "llvm-unknown" ], /maintained phase order/);
    assert.throws(() => windowsLlvmCiJobPlan("configure", f.environment, "win32", "x64"), /Linux x64/);
  });

  test("preflights a fresh configure cohort and rejects output/report/destination aliases or wrong pins", t => {
    const f = fixture_2(t), plan = f.preflightConfigure();
    assert.deepEqual(plan.builderPhases, []);
    assert.ok(!fs.existsSync(plan.stateRoot) && !fs.existsSync(plan.archive));
    assert.equal(plan.toolsArchive.sha256, f.environment["MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256"]);
    assert.equal(plan.hermesArchive.sha256, f.environment["MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256"]);
    assert.equal(fs.readFileSync(f.outputFile, "utf8") + fs.readFileSync(f.summaryFile, "utf8"), "");

    const outputLink = path.join(f.runnerTemp, "output-link");
    fs.symlinkSync(f.outputFile, outputLink);
    assertThrowsEach(f.preflightConfigure, [
      [{ GITHUB_OUTPUT: plan.incomingToolsArchive }, /alias|overlap|distinct|input/i ],
      [{ GITHUB_ENV: plan.incomingToolsArchive }, /alias|overlap|distinct|input/i ],
      [{ GITHUB_ENV: f.outputFile }, /distinct canonical/i ],
      [{ GITHUB_ENV: f.runnerTemp + "/./github-env" }, /distinct canonical/ ],
      [{ GITHUB_ENV: undefined, MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: undefined }, /GITHUB_ENV|workflow output files/i ],
      [{ MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256: "f".repeat(64) }, /external SHA-256 pin/ ],
      [{ MOM_NATIVE_CI_SUFFIX: "other" }, /CI work-root plan/ ],
      [{ GITHUB_OUTPUT: outputLink }, /canonical|regular|redirected/i ],
    ]);
    assertThrowsEach(overrides => f.plan("configure", overrides), [
      [{ MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256: undefined }, /external artifact SHA-256 pin/ ],
      [{ MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(f.runnerTemp, "redirected-descriptor") }, /exact same-run path/ ],
    ]);

    for (const file of [ plan.incomingToolsArchive, plan.incomingHermesArchive, plan.archive, plan.manifest ]) {
      const created = !fs.existsSync(file);
      if (created) { writeFile(file, "artifact"); }
      const alias = file + "-report";
      fs.linkSync(file, alias);
      assert.throws(() => f.preflightConfigure({ GITHUB_ENV: alias }), /must not alias pinned artifacts/);
      fs.unlinkSync(alias);
      if (created) { fs.unlinkSync(file); }
    }
    assert.equal(fs.readFileSync(plan.incomingToolsArchive, "utf8"), "small tools archive fixture\n");
    assert.ok(!fs.existsSync(plan.stateRoot) && fs.readFileSync(f.outputFile, "utf8") === "");

    writeFile(path.join(plan.stateRoot, "keep"), "untouched\n", 0o700);
    fs.chmodSync(plan.stateRoot, 0o700);
    assert.throws(f.preflightConfigure, /fresh local state root/);
    assert.equal(fs.readFileSync(path.join(plan.stateRoot, "keep"), "utf8"), "untouched\n");
  });

  test("refuses stale incoming state and a changed or out-of-order in-place checkpoint", t => {
    const f = fixture_2(t), { stateOutput } = f.configure;
    assertThrowsEach(key => f.plan("configure", { [`MOM_NATIVE_WINDOWS_LLVM_STATE_${key}`]: "a".repeat(64) }),
      [ "PREVIOUS_STAGE", "BUNDLE_SHA256", "MANIFEST_SHA256" ], /stale predecessor/);

    const runId = randomUUID(), name = "llvm-amdgpu", passed = JSON.stringify({ pass: true }), failed = JSON.stringify({ pass: false });
    const object = writeFile(path.join(stateOutput, "build/output.obj"), "object", 0o600);
    const proof = writeFile(path.join(stateOutput, `phase-${name}-${runId}.json`), passed);
    const log = writeFile(path.join(stateOutput, `build-${name}-${runId}.log`), "log");
    const outputs = { "output.obj": "mode:600:sha256:" + sha256("object") };
    const resultFile = writeJson(path.join(stateOutput, "result.json"), { runId, outputs }), state = path.join(stateOutput, "build-state.json");
    assert.equal(verifyWindowsLlvmPrefix(stateOutput, []), runId);
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ name ]), /ENOENT/);

    const checkpoint = {
      version: 1, runId, outputs, role: "windows-llvm21-build-checkpoint", nextPhase: 1, completedPhases: [ name ], stage: "building",
      phaseProofs: [{ name, target: "lib/Target/AMDGPU/all", path: proof, sha256: sha256(passed), log: { path: log, sha256: sha256("log") }}],
    };
    assertThrowsEach(change => { writeJson(state, { ...checkpoint, ...change }); return verifyWindowsLlvmPrefix(stateOutput, [ name ]); },
      [{ runId: randomUUID() }, { stage: "failed" }, { nextPhase: 2 }, { completedPhases: [ "clang" ]}, { phaseProofs: [{ name, path: proof + "-old" }]}],
      /stale, changed or out of order/);

    writeJson(state, checkpoint);
    assert.equal(verifyWindowsLlvmPrefix(stateOutput, [ name ]), runId);
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ "clang" ]), /out of order/);
    for (const file of [ proof, log, state, resultFile ]) {
      fs.linkSync(file, file + "-alias");
      assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ name ]), /canonical singly-linked/);
      fs.unlinkSync(file + "-alias");
    }
    for (const [ file, bytes ] of [[ proof, passed ], [ log, "log" ]]) {
      fs.writeFileSync(file, "swapped");
      assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, [ name ]), /changed or differs/);
      fs.writeFileSync(file, bytes);
    }

    const second = "llvm-nvptx", secondProof = writeFile(proof.replace(name, second), passed), secondLog = writeFile(log.replace(name, second), "log");
    const completedPhases = [ name, second ];
    checkpoint.phaseProofs.push({ name: second, target: "lib/Target/NVPTX/all", path: secondProof, sha256: sha256(passed),
      log: { path: secondLog, sha256: sha256("log") }});
    Object.assign(checkpoint, { completedPhases, nextPhase: 2 });
    writeJson(state, checkpoint);
    assert.equal(verifyWindowsLlvmPrefix(stateOutput, completedPhases), runId);

    fs.writeFileSync(proof, failed);
    checkpoint.phaseProofs[0].sha256 = sha256(failed);
    writeJson(state, checkpoint);
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, completedPhases), /out of order/);

    fs.writeFileSync(object, "forged");
    fs.writeFileSync(proof, passed);
    checkpoint.phaseProofs[0].sha256 = sha256(passed);
    writeJson(state, checkpoint);
    assert.throws(() => verifyWindowsLlvmPrefix(stateOutput, completedPhases), /changed/);
  });

  test("enforces shared llvm-mid, configure reserve, 8-hour run deadline, and seal bounds", t => {
    const started = Date.now(), f = fixture_2(t, started), groupDeadline = String(Math.ceil((started + 55 * 60 * 1000) / 1000));
    const mid = f.plan("llvm-mid", { MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: groupDeadline }, started);
    assertProperties(mid, { jobDeadlineEpoch: groupDeadline, runDeadlineEpoch: f.runDeadlineEpoch });
    assert.ok(mid.budget.remainingMs <= 55 * 60 * 1000 + 1000 && mid.budget.timeoutMs >= 5 * 60 * 1000);
    assert.throws(() => f.plan("llvm-mid", { MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: String(Math.ceil((started + 5 * 60 * 1000) / 1000)) }, started),
      /Insufficient shared job time/);

    const setupFinished = started + (6 * 60 + 18) * 1000;
    const planFor = minutes => f.plan("configure", { MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: String(Math.floor((started + minutes * 60 * 1000) / 1000)) }, setupFinished);
    assert.throws(() => hostSdkDeadline(planFor(28), 6 * 60 * 1000, setupFinished), /Insufficient remaining stage budget/);
    const current = planFor(55), deadline = Number(hostSdkDeadline(current, 6 * 60 * 1000, setupFinished)) * 1000;
    assert.ok(deadline - setupFinished >= 17 * 60 * 1000 && deadline - setupFinished <= 25 * 60 * 1000);
    assert.ok(deadline <= Number(current.jobDeadlineEpoch) * 1000 - 6 * 60 * 1000 && deadline <= Number(current.runDeadlineEpoch) * 1000 - 6 * 60 * 1000);
    assert.throws(() => hostSdkDeadline({ ...current, runDeadlineEpoch: String(Math.floor((setupFinished + 22 * 60 * 1000) / 1000)) },
      6 * 60 * 1000, setupFinished), /Insufficient remaining stage budget/);

    assertThrowsEach(([ stage, overrides ]) => f.plan(stage, overrides), [
      [[ "configure", { MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: "1000000000" }], /expired|60-minute|Insufficient/ ],
      [[ "configure", { MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: String(Math.ceil((Date.now() + 9 * 60 * 60 * 1000) / 1000)) }], /8-hour run bound/ ],
      [[ "llvm-amdgpu", { MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: undefined }], /original run deadline/ ],
      [[ "llvm-amdgpu", { GITHUB_JOB: "j".repeat(64) }], /workflow job identity/ ],
    ]);
    const minted = f.plan("configure", { MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: undefined });
    assert.ok(Number(minted.runDeadlineEpoch) * 1000 >= Date.now() + 7 * 60 * 60 * 1000 &&
      Number(minted.runDeadlineEpoch) * 1000 <= Date.now() + 8 * 60 * 60 * 1000);
    assert.equal(fs.existsSync(f.configure.stateRoot), false);

    const audit = f.plan("audit"), transport = require("../scripts/native-ci-windows-llvm"), admission = sha256("evidence");
    writeFile(path.join(audit.stateOutput, "admitted.json"), "evidence");
    assert.throws(() => sealWindowsLlvm(f.configure, admission), /audit pin/);
    assert.throws(() => sealWindowsLlvm(audit, "b".repeat(64)), /external SHA-256/);
    t.mock.method(transport, "packWindowsNativeLlvmState", () => ({ manifest: {}, manifestSha256: "a".repeat(64) }));
    assert.throws(() => sealWindowsLlvm(audit, admission), /canonical external hash/);
    assert.ok(!fs.existsSync(audit.manifest) && fs.readFileSync(f.outputFile, "utf8") === "");
  });
});

test.describe("Windows LLVM descriptor producer output pins", { skip: process.platform !== "linux" }, () => {
  test("validates producer descriptor pins before state creation and rejects changed bytes, missing pins, or wrong paths", t => {
    const { configure: plan } = fixture_2(t), { descriptorOutput, provenanceOutput } = plan.descriptorState;
    const wrongPath = path.join(plan.stateRoot, "descriptor.json");
    assert.notEqual(descriptorOutput, wrongPath);
    const jobGenerated = {
      windows_llvm_descriptor_path: writeFile(descriptorOutput, "{}\n"),
      windows_llvm_descriptor_provenance_path: writeFile(provenanceOutput, "{}\n"),
      windows_llvm_descriptor_sha256: sha256("{}\n"), windows_llvm_descriptor_provenance_sha256: sha256("{}\n"),
    };
    assert.doesNotThrow(() => windowsLlvmDescriptorProducerPins(jobGenerated, descriptorOutput, provenanceOutput));
    assert.throws(() => windowsLlvmDescriptorProducerPins(jobGenerated, wrongPath, provenanceOutput), /inconsistent paths or pins/);
    assert.equal(fs.existsSync(plan.stateRoot), false);

    const root = fs.realpathSync(baseTempDir(t, "mom-windows-llvm-descriptor-pins-"));
    const descriptorPath = writeFile(path.join(root, "descriptor.json"), '{"version":1}\n', { flag: "wx", mode: 0o444 });
    const provenancePath = writeFile(path.join(root, "provenance.json"), '{"status":"PASS"}\n', { flag: "wx", mode: 0o444 });
    const generated = {
      windows_llvm_descriptor_path: descriptorPath, windows_llvm_descriptor_sha256: sha256('{"version":1}\n'),
      windows_llvm_descriptor_provenance_path: provenancePath, windows_llvm_descriptor_provenance_sha256: sha256('{"status":"PASS"}\n'),
    };
    assert.deepEqual(windowsLlvmDescriptorProducerPins(generated, descriptorPath, provenancePath), {
      descriptorSha: generated.windows_llvm_descriptor_sha256, provenanceSha: generated.windows_llvm_descriptor_provenance_sha256,
    });
    assert.deepEqual([ fs.readFileSync(descriptorPath, "utf8"), fs.readFileSync(provenancePath, "utf8") ], [ '{"version":1}\n', '{"status":"PASS"}\n' ]);

    const missing = { ...generated };
    delete missing.windows_llvm_descriptor_sha256;
    assertThrowsEach(([ gen, desc, prov ]) => windowsLlvmDescriptorProducerPins(gen, desc, prov), [
      [ missing, descriptorPath, provenancePath ],
      [ generated, path.join(root, "other.json"), provenancePath ],
      [ generated, descriptorPath, path.join(root, "other-provenance.json") ],
    ], /inconsistent paths or pins/);

    rewriteReadOnly(descriptorPath, '{"version":2}\n');
    assert.throws(() => windowsLlvmDescriptorProducerPins(generated, descriptorPath, provenancePath), /external SHA-256 pin/);
    rewriteReadOnly(descriptorPath, '{"version":1}\n');
    rewriteReadOnly(provenancePath, '{"status":"PASS","changed":true}\n');
    assert.throws(() => windowsLlvmDescriptorProducerPins(generated, descriptorPath, provenancePath), /external SHA-256 pin/);
  });
});

const manifestHash = value => sha256(JSON.stringify(value) + "\n");

function fixture_1(t, { checkpoint = true } = {}) {
  const runnerTemp = baseTempDir(t, "mom-win-llvm-state-"), run = String(Date.now()) + String(process.pid), suffix = "ci-" + run + "-1",
    root = path.join("/tmp", "mom-native-windows-llvm21-" + suffix), outputFile = writeFile(path.join(runnerTemp, "github-output"), "", { flag: "wx" }),
    summaryFile = writeFile(path.join(runnerTemp, "github-summary"), "", { flag: "wx" }),
    archiveRoot = plainTempDir(t, "mom-win-llvm-archive-", "/var/tmp"), now = Date.now(),
    epoch = minutes => String(Math.ceil((now + minutes * 60 * 1000) / 1000)),
    environment = { RUNNER_TEMP: runnerTemp, MOM_NATIVE_CI_SUFFIX: suffix, GITHUB_JOB: "llvm_configure",
      MOM_NATIVE_WINDOWS_LLVM_DIR: root, MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: epoch(7 * 60),
      MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: epoch(55), MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: "2",
      GITHUB_OUTPUT: outputFile, GITHUB_STEP_SUMMARY: summaryFile },
    state = ci_1.windowsNativeLlvmCiStatePaths(environment, "linux", "x64"), inputRoot = path.join(runnerTemp, "inputs"),
    tools = path.join(inputRoot, "tools"), sdk = path.join(inputRoot, "sdk"), include = mkdir(path.join(sdk, "include")),
    mappedHeader = writeFile(path.join(inputRoot, "windows.h"), "/* fixture */\n", { flag: "wx" }),
    overlay = writeFile(path.join(inputRoot, "overlay.json"), JSON.stringify({ version: 0, "case-sensitive": false, "use-external-names": true,
      roots: [{ type: "file", name: path.join(include, "windows.h"), "external-contents": mappedHeader }]}), { flag: "wx" }),
    archive = path.join(archiveRoot, archiveName),
    toolPaths = { clangCl: path.join(tools, "clang-cl"), lldLink: path.join(tools, "lld-link"), llvmNm: path.join(tools, "llvm-nm"),
      clangResourceInclude: mkdir(path.join(tools, "resource")) };
  mkdir(state.root, 0o700);
  ci_1.windowsNativeLlvmCiDeadlineRecord(state, true);
  mkdir(state.output, 0o700);
  const descriptor = { version: 1, tools: toolPaths, windowsSdk: { overlay, sourceRoot: path.join(sdk, "source"),
    includeRoots: [ include ], libraryRoots: [ path.join(sdk, "lib") ], msvcLibraries: [ path.join(sdk, "lib", "libcmt.lib") ],
    ucrtLibraries: [ path.join(sdk, "lib", "libucrt.lib") ], importLibraries: [ path.join(sdk, "lib", "kernel32.lib") ]}};
  writeFile(state.descriptor, JSON.stringify(descriptor) + "\n", { flag: "wx", mode: 0o444 });
  const descriptorSha256 = fileHash_1(state.descriptor), plan = { output: state.output, descriptorFile: state.descriptor, archive,
    tools: { cmake: path.join(tools, "cmake"), ninja: path.join(tools, "ninja") }, jobs: 2 };
  writeFile(state.result, JSON.stringify({ role: "windows-llvm21-host-sdk", stage: "configured", buildOnly: true, compiled: false,
    executed: false, publicationQualified: false, plan, fingerprints: { [state.descriptor]: descriptorSha256 }}) + "\n", { flag: "wx", mode: 0o444 });
  if (checkpoint) {
    writeFile(path.join(state.output, "build-state.json"), JSON.stringify({ version: 1, role: "fixture checkpoint", runId: suffix }) + "\n", { flag: "wx", mode: 0o444 });
  }
  t.after(() => fs.rmSync(state.root, { recursive: true, force: true }));
  return { runnerTemp, archiveRoot, environment, state, archive, now, epoch, descriptor, descriptorSha256, outputFile, summaryFile };
}

test.describe("Windows LLVM build-state transport", { skip: process.platform !== "linux" }, () => {
  test("one audited handoff preserves all six deadlines and the three external pins", async t => {
    const { windowsLlvmCiJobPlan, sealWindowsLlvmArtifacts } = require("../scripts/native-ci-windows-llvm"),
      { chainContext } = require("../scripts/ci/job"), f = fixture_1(t), hash = "1".repeat(64),
      env = { ...f.environment, GITHUB_JOB: "llvm", MOM_CI_DEADLINE_EPOCH: f.epoch(55),
        MOM_NATIVE_WINDOWS_LLVM_DESCRIPTOR_DIR: path.join(f.runnerTemp, "mom-native-windows-llvm21-descriptor-" + f.state.suffix),
        MOM_NATIVE_LINUX_LLVM_TOOLS_BUNDLE_SHA256: hash, MOM_NATIVE_LINUX_LLVM_TOOLS_HANDOFF_SHA256: hash,
        MOM_NATIVE_WINDOWS_LLVM_HERMES_BUNDLE_SHA256: hash, MOM_NATIVE_WINDOWS_LLVM_HERMES_HANDOFF_SHA256: hash },
      audit = windowsLlvmCiJobPlan("audit", env), admitted = path.join(f.state.output, "admitted.json");
    for (const stage of [ "llvm-amdgpu", "llvm-mid", "clang", "lld", "audit" ]) {
      ci_1.windowsNativeLlvmCiDeadlineRecord(ci_1.windowsNativeLlvmCiStatePaths({ ...env, GITHUB_JOB: "llvm_" + stage }), true);
    }
    fs.writeFileSync(admitted, "{}\n", { flag: "wx", mode: 0o444 });
    const admission = fileHash_1(admitted);
    await sealWindowsLlvmArtifacts(chainContext(env), audit, admission);
    const manifest = readJson(audit.manifest), bundle = fileHash_1(audit.archive), pin = fileHash_1(audit.manifest);
    assert.equal(manifest.producerJob, "llvm_audit");
    assert.equal(manifest.bindings.jobDeadlines.length, 6);
    assert.equal(pin, manifestHash(manifest));
    assert.equal(fs.readFileSync(f.outputFile, "utf8"), "bundle_sha256=" + bundle + "\nmanifest_sha256=" + pin + "\nadmission_sha256=" + admission + "\n");
    fs.rmSync(f.state.root, { recursive: true });
    restoreWindowsNativeLlvmState(audit.archive, bundle, manifest, pin, { ...env, GITHUB_JOB: "windows_host" });
    assert.equal(fileHash_1(admitted), admission);
  });

  test("restored state admission requires the external SDK overlay to be reconstructed first", t => {
    const f = fixture_1(t), overlay = f.descriptor.windowsSdk.overlay, bytes = fs.readFileSync(overlay),
      packed = packWindowsNativeLlvmState(f.archive, f.environment, f.now),
      receiver = { ...f.environment, GITHUB_JOB: "llvm_build_amdgpu", MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: f.epoch(50) };
    fs.rmSync(f.state.root, { recursive: true }); fs.unlinkSync(overlay);
    assert.throws(() => restoreWindowsNativeLlvmState(f.archive, packed.manifest.archive.sha256,
      packed.manifest, packed.manifestSha256, receiver, f.now), /ENOENT.*overlay\.json/);
    fs.rmSync(f.state.root, { recursive: true }); fs.writeFileSync(overlay, bytes, { flag: "wx" });
    assert.doesNotThrow(() => restoreWindowsNativeLlvmState(f.archive, packed.manifest.archive.sha256,
      packed.manifest, packed.manifestSha256, receiver, f.now));
  });

  const roundTrip = (f, extraFiles = []) => {
    const runDeadlineRecord = f.state.runDeadlineRecord;
    if (!runDeadlineRecord) { throw new Error("Fixture must use the cross-job run deadline contract"); }
    const checkpoint = path.join(f.state.output, "build-state.json"), names = [ f.state.descriptor, f.state.result,
        ...(fs.existsSync(checkpoint) ? [ checkpoint ] : []), runDeadlineRecord, f.state.deadlineRecord,
        ...extraFiles ],
      before = new Map(names.map(file => [ file, { sha256: fileHash_1(file), mtimeMs: fs.statSync(file).mtimeMs }])),
      packed = packWindowsNativeLlvmState(f.archive, f.environment, f.now), archiveSha256 = packed.manifest.archive.sha256;
    assert.equal(packed.manifest.producerJob, "llvm_configure");
    assert.equal(packed.manifest.bindings.checkpointSha256, before.get(checkpoint)?.sha256 || null);
    assert.equal(packed.manifestSha256, manifestHash(packed.manifest));
    fs.rmSync(f.state.root, { recursive: true });
    const receiver = { ...f.environment, GITHUB_JOB: "llvm_build_lld", MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: f.epoch(50) };
    const restored = restoreWindowsNativeLlvmState(f.archive, archiveSha256, packed.manifest, packed.manifestSha256, receiver, f.now);
    assert.equal(restored.state.root, f.state.root);
    for (const file of names) {
      assert.equal(fileHash_1(file), before.get(file)?.sha256);
      assert.equal(fs.statSync(file).mtimeMs, before.get(file)?.mtimeMs);
    }
    assert.ok(fs.existsSync(path.join(f.state.root, "ci-job-deadline-llvm_build_lld.json")), "receiving job gets its own immutable deadline record");
    assert.equal(fileHash_1(f.archive), archiveSha256);
    return { packed, receiver, archiveSha256 };
  };

  test("round-trips configured state with and without a later build checkpoint", t => {
    const withCheckpoint = fixture_1(t), safeLink = path.join(withCheckpoint.state.output, "descriptor-link.json");
    fs.symlinkSync("../descriptor.json", safeLink);
    const result = roundTrip(withCheckpoint, [ safeLink ]);
    assert.ok(result.packed.manifest.bindings.checkpointSha256);
    assert.equal(fs.lstatSync(safeLink).isSymbolicLink(), true, "bounded relative link remains a link after transport");
    assert.equal(fs.readFileSync(safeLink, "utf8"), fs.readFileSync(withCheckpoint.state.descriptor, "utf8"));
    const configuredOnly = fixture_1(t, { checkpoint: false }), noCheckpoint = roundTrip(configuredOnly);
    assert.equal(noCheckpoint.packed.manifest.bindings.checkpointSha256, null,
      "a configure-only job is transportable before the first build phase creates a checkpoint");
  });

  test("resumes a later job after the producer job expired without extending the original run", t => {
    const f = fixture_1(t, { checkpoint: false }), packed = packWindowsNativeLlvmState(f.archive, f.environment, f.now),
      originalRun = fs.readFileSync(f.state.runDeadlineRecord || "");
    fs.rmSync(f.state.root, { recursive: true });
    t.mock.method(Date, "now", () => f.now + 70 * 60 * 1000);
    const receiver = { ...f.environment, GITHUB_JOB: "llvm_next_job", MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: f.epoch(120) },
      restored = restoreWindowsNativeLlvmState(f.archive, packed.manifest.archive.sha256, packed.manifest,
        packed.manifestSha256, receiver);
    assert.deepEqual(fs.readFileSync(restored.state.runDeadlineRecord || ""), originalRun);
    assert.equal(readJson(restored.state.deadlineRecord).deadlineEpoch, f.epoch(120));
    const next = packWindowsNativeLlvmState(path.join(f.archiveRoot, "next-state.tar"), receiver);
    assert.equal(next.manifest.runDeadlineEpoch, packed.manifest.runDeadlineEpoch);
    assert.equal(next.manifest.bindings.jobDeadlines.length, 2);
  });

  test("rejects corrupt pins and extended or expired shared deadlines before extraction", t => {
    const f = fixture_1(t), packed = packWindowsNativeLlvmState(f.archive, f.environment, f.now), sha = packed.manifest.archive.sha256;
    fs.rmSync(f.state.root, { recursive: true });
    const receiver = { ...f.environment, GITHUB_JOB: "llvm_build_lld", MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: f.epoch(50) };
    const oversized = key => {
      const m = { ...packed.manifest, archive: { ...packed.manifest.archive, [key]: (key === "bytes" ? 16 : 64) * 1024 ** 3 + 1 }};
      return [ sha, m, manifestHash(m), receiver ];
    };
    assertThrowsEach(([ s, m, mh, env ]) => restoreWindowsNativeLlvmState(f.archive, s, m, mh, env, f.now), [
      [[ "0".repeat(64), packed.manifest, packed.manifestSha256, receiver ], /external same-run/ ],
      [[ sha, packed.manifest, "0".repeat(64), receiver ], /external SHA-256 pin/ ],
      [[ sha, packed.manifest, packed.manifestSha256, { ...receiver, MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH: f.epoch(7 * 60 + 1) }], /same-run archive/ ],
      [[ sha, packed.manifest, packed.manifestSha256, { ...receiver, MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: f.epoch(8 * 60) }], /deadline|same-run archive/ ],
      [[ sha, packed.manifest, packed.manifestSha256, { ...receiver, MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: String(Math.floor(f.now / 1000) - 1) }], /deadline is expired/ ],
      [ oversized("bytes"), /manifest is invalid/ ],
      [ oversized("expandedBytes"), /manifest is invalid/ ],
    ]);
    assert.equal(fs.existsSync(f.state.root), false);
  });

  test("rejects an existing destination, aliased archive, and archive byte drift", t => {
    const f = fixture_1(t), packed = packWindowsNativeLlvmState(f.archive, f.environment, f.now), sha = packed.manifest.archive.sha256,
      receiver = { ...f.environment, GITHUB_JOB: "llvm_build_lld",
        MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH: f.epoch(50) };
    assert.throws(() => restoreWindowsNativeLlvmState(f.archive, sha, packed.manifest, packed.manifestSha256, receiver, f.now), /fresh canonical/);
    fs.rmSync(f.state.root, { recursive: true });
    const hardlink = path.join(f.archiveRoot, "linked.tar"); fs.linkSync(f.archive, hardlink);
    assert.throws(() => restoreWindowsNativeLlvmState(hardlink, sha, packed.manifest, packed.manifestSha256, receiver, f.now), /singly-linked/);
    const tampered = path.join(f.archiveRoot, "tampered.tar"); fs.copyFileSync(f.archive, tampered); fs.appendFileSync(tampered, "tamper");
    assert.throws(() => restoreWindowsNativeLlvmState(tampered, sha, packed.manifest, packed.manifestSha256, receiver, f.now), /external SHA-256 and size pins/);
    assert.equal(fileHash_1(f.archive), sha); assert.equal(fs.existsSync(f.state.root), false);
  });

  test("rejects absolute and escaping symlinks without retaining an archive", t => {
    const cases = [
      [ "absolute-link", "absolute" ], [ "relative-escape", "relative" ],
    ];
    for (const [ name, target ] of cases) {
      const f = fixture_1(t), link = path.join(f.state.output, name), linkTarget = target === "absolute"
        ? f.outputFile : path.relative(f.state.output, f.outputFile);
      fs.symlinkSync(linkTarget, link);
      assert.throws(() => packWindowsNativeLlvmState(f.archive, f.environment, f.now), /symlink|symbolic|escape|outside|contained|link/i);
      assert.equal(fs.existsSync(f.archive), false, "rejected external links do not leave a partial archive");
      fs.rmSync(f.state.root, { recursive: true, force: true });
      fs.rmSync(f.runnerTemp, { recursive: true, force: true });
      fs.rmSync(f.archiveRoot, { recursive: true, force: true });
    }
  });
});
