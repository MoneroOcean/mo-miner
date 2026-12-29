"use strict";

const {
  test, describe, assert, fs, path, repo, assertFields, assertImportExcludes, assertProperties,
  assertRejectsEach, assertRows, editJson, mkdir, readJson, rewriteReadOnly, runNode, sha256, tempDir,
  withSymlinkSwap, writeFile,
} = require("./common/host-test");
const {
  fetchSdkSources, fetchArchiveCohort, fetchIoArchives, fetchBuildArchives, fetchWindowsOpenSslArchives,
  fetchNvrtcArchives, fetchWindowsHostSdkArchives, verifyBuildArchives, verifyWindowsOpenSslArchives,
  verifyIoArchives, verifyNvrtcArchives, verifyWindowsHostSdkArchives, nvrtcArchiveCatalog, nvrtcSourceRecipe,
  fetchZstdArchive, verifyZstdArchive, zstdArchiveCatalog, zstdSourceRecipe, ioArchiveUrls, buildArchiveUrls,
  origins, runGit, gitSourceComponents, sourceRecipe, buildSourceRecipe, windowsHostSdkCatalog,
  windowsHostSdkArchiveCatalog,
} = require("../scripts/fetch-native-sdk-sources");
const { sdkComponents, validateSourceRoots } = require("../scripts/prepare-native-sdk-sources");
const { ioPins } = require("../scripts/build-native-io");
const { archiveName, archiveSha256 } = require("../scripts/native-llvm-sdk");
const { opensslPin, opensslBuildRecipe } = require("../scripts/build-native-openssl");
const { hermesPins } = require("../scripts/build-native-hermes");
const { zstdPin, zstdBuildRecipe } = require("../scripts/build-native-zstd");

const linuxOnly = { skip: process.platform !== "linux" };
const buildEnv = () => ({ MOM_AOT_BUILD_ONLY: "1" });
const gitEnv = () => ({ PATH: process.env["PATH"], MOM_AOT_BUILD_ONLY: "1" });
const hashesOf = (data) => Object.fromEntries(Object.entries(data).map(([ k, v ]) => [ k, { sha256: sha256(v) }]));
const stalledFetch = (_url, { signal }) => new Promise((_resolve, reject) => {
  signal.addEventListener("abort", () => reject(signal.reason || new Error("aborted")), { once: true });
});
const fixture = (t) => { const root = tempDir(t, "mom-sdk-fetch-"), output = path.join(root, "fetched"); return { root, output, receipt: path.join(output, "fetch.json") }; };

function mockGit(t, options = {}) {
  const f = fixture(t), git = writeFile(path.join(f.root, "git"), "#!/bin/sh\nprintf 'git version 2.45.0\\n'\n", 0o755);
  const calls = [], pins = new Map();
  async function run(gitCmd, args, env, log, deadline) {
    calls.push({ git: gitCmd, args, env, log, deadline });
    if (options.mutateTool && calls.length === 1) { fs.writeFileSync(gitCmd, "mutated git tool\n"); }
    if (args[0] === "init") {
      const root = args.at(-1) || ""; mkdir(path.join(root, "objects/pack")); writeFile(path.join(root, "config"), "[core]\n\tbare = true\n");
      return;
    }
    if (args[0] !== "-C") { return; }
    const root = args[1] || "", sub = args[2];
    if (sub === "remote") {
      const origin = args.at(-1) || ""; pins.set(root, { origin });
      fs.appendFileSync(path.join(root, "config"), `[remote "origin"]\n\turl = ${options.invalidOrigin ? "https://github.com/attacker/fake.git" : origin}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n${options.promisor ? "\tpromisor = true\n" : ""}`);
    } else if (sub === "fetch") {
      if (options.failFetch) { throw new Error("mock fetch failure"); }
      const pin = args.at(-1) || ""; pins.get(root).revision = pin;
      if (options.shallow !== false) { writeFile(path.join(root, "shallow"), pin + "\n"); }
      if (options.promisor) { writeFile(path.join(root, "objects/pack/test.promisor"), "promisor\n"); }
    } else if (sub === "cat-file") {
      assert.equal(args.at(-1), pins.get(root)?.revision + "^{commit}");
    } else if (sub === "update-ref") {
      assert.ok(args[3] === "refs/heads/mom-native-source" && args[4] === pins.get(root)?.revision);
      writeFile(path.join(root, "refs/heads/mom-native-source"), args[4] + "\n");
    } else if (sub === "symbolic-ref") {
      assert.deepEqual(args.slice(3), [ "HEAD", "refs/heads/mom-native-source" ]);
      writeFile(path.join(root, "HEAD"), "ref: refs/heads/mom-native-source\n");
    } else if (sub === "fsck") { assert.ok(pins.has(root)); }
  }
  return { ...f, git, run, calls };
}

function archiveResponse(url, status, body, headerValues = {}) {
  const bytes = Buffer.isBuffer(body) ? body : Buffer.from(body);
  return { status, url, body: ReadableStream.from(bytes.length ? [ bytes ] : []), headers: { get: (name) => headerValues[name.toLowerCase()] ?? null }};
}
const archiveBody = (bytes, headers = { "content-length": String(bytes.length) }) => (url) => archiveResponse(url, 200, bytes, headers);
const redirectTo = (location) => (url) => archiveResponse(url, 302, "", { location });
const mockArchiveFetch = (routes, calls = []) => async (url, { redirect }) => {
  calls.push(url); assert.equal(redirect, "manual");
  if (typeof routes === "function") { return routes(url); }
  assert.ok(Object.hasOwn(routes, url), "Unexpected fake archive URL: " + url);
  return routes[url](url);
};

function pinnedArchiveFixture(bytes, fetchImpl, options = {}) {
  const pins = hashesOf({ payload: bytes });
  return {
    target: "windows-sdk-supplemental", sourceLabel: "Windows SDK supplemental", archiveLabel: "Windows SDK payload",
    specs: { payload: { fileName: options.fileName || "fixture.vsix", url: "https://download.visualstudio.microsoft.com/package/fixture.vsix", origins: [ "https://download.visualstudio.microsoft.com" ]}},
    pins, maxBytes: options.maxBytes ?? 1024, timeoutMs: options.timeoutMs ?? 1000,
    recipeFor: () => ({ files: {}, graph: { "scripts/windows-sdk-payload-lock.js": "a".repeat(64) }}),
    pinSnapshot: () => JSON.stringify(pins), fetchImpl,
  };
}
const testIoPins = (payloads) => ({ libuv: { ...ioPins.libuv, sha256: sha256(payloads.libuv) }, zlib: { ...ioPins.zlib, sha256: sha256(payloads.zlib) }});

function assertPromotedArchive(row, expectedBytes, expectedName, expectedUrl) {
  assert.ok(row);
  if (expectedName) { assert.equal(path.basename(row.path), expectedName); }
  if (expectedUrl) { assert.equal(row.url, expectedUrl); }
  assert.equal(fs.readFileSync(row.path).compare(expectedBytes), 0, row.path);
  assertFields(row, { bytes: expectedBytes.length, sha256: sha256(expectedBytes) }, row.path);
  assert.equal(fs.statSync(row.path).mode & 0o222, 0, row.path);
}

function assertRecipe(receipt, buildRecipe) {
  assert.deepEqual(receipt.recipe.files, buildRecipe().graph);
  assert.equal(receipt.recipe.sha256, sha256(JSON.stringify(buildRecipe())));
}

function assertCliFailure(args, env = { ...process.env, ...buildEnv() }, pattern = /Usage: fetch-native-sdk-sources/) {
  const res = runNode("scripts/fetch-native-sdk-sources.js", args, { env });
  assert.notEqual(res.status, 0); assert.match(res.stderr, pattern);
}

function assertCliNetworkPair(t, fetchMode, checkExcess = false) {
  const { output } = fixture(t), verifyMode = "verify-" + fetchMode;
  assertCliFailure([ fetchMode, output ], buildEnv());
  assertCliFailure([ verifyMode, output, "--allow-network" ], buildEnv());
  if (checkExcess) { assertCliFailure([ verifyMode, output, "", "ignored" ], buildEnv()); }
  assert.equal(fs.existsSync(output), false);
}

async function assertFetchedGitCohort(t, target, expected, env = gitEnv()) {
  const f = mockGit(t), result = await fetchSdkSources(target, f.git, f.output, env, true, { run: f.run });
  const roots = readJson(path.join(f.output, "roots.json")), names = Object.keys(expected).sort();
  assert.deepEqual(result.recipe.files, sourceRecipe(target).graph);
  assert.deepEqual(Object.keys(roots).sort(), names); assert.deepEqual(Object.keys(result.components).sort(), names);
  for (const [ name, { revision }] of Object.entries(expected)) {
    const root = roots[name]; assert.ok(root && fs.statSync(root).isDirectory());
    assert.deepEqual(result.components[name], { origin: origins[name], revision, root, gitDirectory: "bare", shallow: true, partialClone: false });
    assert.equal(fs.realpathSync(root), root);
    assert.equal(fs.readFileSync(path.join(root, "refs/heads/mom-native-source"), "utf8").trim(), revision);
    assert.equal(fs.readFileSync(path.join(root, "HEAD"), "utf8"), "ref: refs/heads/mom-native-source\n");
  }
  const fetches = f.calls.filter((c) => c.args[0] === "-C" && c.args[2] === "fetch");
  assert.deepEqual(fetches.map((c) => c.args.at(-1)).sort(), Object.values(expected).map((c) => c.revision).sort());
  assert.ok(f.calls.every((c) => !c.args.includes("checkout") && !c.args.includes("apply") && !c.args.some((a) => a.startsWith("--filter"))));
  assertFields(result, { status: "PASS", compiled: false, networked: true, publicationQualified: false });
  return { ...f, result, roots, fetches };
}

async function assertGitGuardSuite(t, target) {
  const f = mockGit(t), env = gitEnv();
  await assert.rejects(fetchSdkSources(target, f.git, f.output, env, false, { run: f.run }), /explicit --allow-network/);
  await assert.rejects(fetchSdkSources(target, f.git, f.output, { ...env, MOM_AOT_BUILD_ONLY: "0" }, true, { run: f.run }), /MOM_AOT_BUILD_ONLY=1/);
  assert.ok(f.calls.length === 0 && !fs.existsSync(f.output));
  const keep = writeFile(path.join(f.output, "keep"), "safe");
  await assert.rejects(fetchSdkSources(target, f.git, f.output, env, true, { run: f.run }), /new absolute directory/);
  assert.equal(fs.readFileSync(keep, "utf8"), "safe");
  for (const [ opts, expected ] of [
    [{ invalidOrigin: true }, /Fetched SDK Git root/ ], [{ promisor: true }, /Fetched SDK Git root/ ],
    [{ shallow: false }, /Fetched SDK Git root/ ], [{ failFetch: true }, /mock fetch failure/ ],
    [{ mutateTool: true }, /Git tool, SDK source pins, or preparation recipe changed/ ],
  ]) {
    const g = mockGit(t, opts);
    await assert.rejects(fetchSdkSources(target, g.git, g.output, env, true, { run: g.run, retryDelaysMs: [ 0, 0 ]}), expected);
    assert.ok(!fs.existsSync(path.join(g.output, "roots.json")) && !fs.existsSync(g.receipt));
  }
  const d = mockGit(t); let reads = 0;
  await assert.rejects(fetchSdkSources(target, d.git, d.output, env, true, {
    run: d.run, sourceRecipe: (tgt) => { const cur = sourceRecipe(tgt); return ++reads === 1 ? cur : { ...cur, graph: { ...cur.graph, drift: "0".repeat(64) }}; },
  }), /recipe changed/);
  assert.ok(reads === 2 && !fs.existsSync(path.join(d.output, "roots.json")));
}

async function assertArchiveRollback(t, invoke, options, pattern) {
  const { output } = fixture(t);
  await assert.rejects(invoke(output, buildEnv(), true, options), pattern);
  assert.equal(fs.existsSync(output), false);
}

async function assertBadCohortHashes(t, acquire, badList, pattern) {
  const f = fixture(t); let calls = 0;
  const fetch = async (url) => { calls++; return archiveResponse(url, 200, "unused"); };
  await assertRejectsEach((hashes) => acquire(f.output, buildEnv(), true, { fetch, hashes }), badList, pattern);
  assert.ok(calls === 0 && !fs.existsSync(f.output));
}

async function assertArchiveNetworkGuards(t, acquire, pins, { maxCeiling, maxTimeoutMs, downgradeHost, checkTimeout = true, checkRepoPath = false }) {
  const invoke = (out, env, allow, options) => acquire(out, env, allow, { ...pins, ...options });
  const f = fixture(t), okFetch = async (url) => archiveResponse(url, 200, "unused");
  const attempt = (out, options) => invoke(out, buildEnv(), true, { fetch: okFetch, ...options });
  await assert.rejects(invoke(f.output, buildEnv(), false, { fetch: okFetch }), /explicit --allow-network/);
  await assert.rejects(invoke(f.output, { MOM_AOT_BUILD_ONLY: "0" }, true, { fetch: okFetch }), /MOM_AOT_BUILD_ONLY=1/);
  if (maxCeiling !== undefined) { await assert.rejects(attempt(f.output, { maxBytes: maxCeiling + 1 }), /may only be narrowed/); }
  if (maxTimeoutMs !== undefined) { await assert.rejects(attempt(f.output, { timeoutMs: maxTimeoutMs + 1 }), /may only be narrowed/); }
  await assert.rejects(attempt("relative-output"), /new absolute directory/);
  assert.equal(fs.existsSync(f.output), false);
  for (const [ name, expected, link ] of [[ "existing", "preserved" ], [ "sym-preserved", "safe", "sym-out" ]]) {
    const target = path.join(f.root, name), keep = writeFile(path.join(target, "keep"), expected), output = link ? path.join(f.root, link) : target;
    if (link) { fs.symlinkSync(target, output, "dir"); }
    await assert.rejects(attempt(output), /new absolute directory/); assert.equal(fs.readFileSync(keep, "utf8"), expected);
  }
  if (checkRepoPath) {
    const inside = path.join(__dirname, "fetch-never-create");
    await assert.rejects(attempt(inside), /outside the repository/); assert.equal(fs.existsSync(inside), false);
  }
  for (const location of [ "https://attacker.example/payload", `http://${downgradeHost}/payload` ]) {
    let calls = 0;
    await assertArchiveRollback(t, invoke, { fetch: async (url) => { calls++; return archiveResponse(url, 302, "", { location }); } }, /left its approved HTTPS origin/);
    assert.equal(calls, 1);
  }
  await assertArchiveRollback(t, invoke, { fetch: async () => archiveResponse("https://attacker.example/payload", 200, "x") }, /response left its approved HTTPS origin/);
  for (const headers of [{ "content-length": "999" }, {}]) {
    await assertArchiveRollback(t, invoke, { fetch: async (url) => archiveResponse(url, 200, "too many bytes", headers), maxBytes: 3 }, /configured archive bound/);
  }
  if (checkTimeout) { await assertArchiveRollback(t, invoke, { fetch: stalledFetch, timeoutMs: 20 }, /component deadline exceeded/); }
}

async function fetchedArchives(t, acquire, verify, options, verifyOptions = { hashes: options.hashes }) {
  const f = fixture(t), result = await acquire(f.output, buildEnv(), true, options);
  return { ...f, result, verify: (overrides) => verify(f.output, { ...verifyOptions, ...overrides }) };
}

function verifyUnchanged({ receipt, verify }) {
  const before = fs.statSync(receipt, { bigint: true }), bytes = fs.readFileSync(receipt), verified = verify(), after = fs.statSync(receipt, { bigint: true });
  assert.deepEqual(fs.readFileSync(receipt), bytes);
  assertProperties(after, { mtimeNs: before.mtimeNs, ctimeNs: before.ctimeNs });
  return verified;
}

function assertOfflineArchiveTamper({ root, output, receipt, result, verify }, key, checkSymlink = false) {
  const archive = result.archives[key].path, origBytes = fs.readFileSync(archive), origReceipt = fs.readFileSync(receipt, "utf8");
  rewriteReadOnly(archive, Buffer.alloc(origBytes.length, 0x58)); assert.throws(verify, /digest differs/); rewriteReadOnly(archive, origBytes);
  fs.chmodSync(archive, 0o644); assert.throws(verify, /read-only, single-link regular file/); fs.chmodSync(archive, 0o444);
  const link = path.join(root, "second-link"); fs.linkSync(archive, link); assert.throws(verify, /read-only, single-link regular file/); fs.unlinkSync(link);
  if (checkSymlink) { withSymlinkSwap(archive, path.join(root, "archive-target"), false, () => assert.throws(verify, /read-only, single-link regular file/)); }
  const extra = writeFile(path.join(output, "extra"), "unexpected"); assert.throws(verify, /only its receipt and pinned archive cohort/); fs.unlinkSync(extra);
  for (const [ mutate, re ] of [
    [ (r) => { r.target = "tampered-target"; }, /valid build-only/ ], [ (r) => { r.compiled = true; }, /valid build-only/ ],
    [ (r) => { r.fetcherSha256 = "not-a-sha256"; }, /invalid fetcher provenance/ ], [ (r) => { r.recipe.sha256 = "0".repeat(64); }, /stale builder recipe provenance/ ],
  ]) { editJson(receipt, mutate); assert.throws(verify, re); rewriteReadOnly(receipt, origReceipt); }
}

describe("native SDK source acquisition", () => {
  test("ordinary fetcher import stays independent of the GPU SDK builders and release graph", linuxOnly, () => {
    assertImportExcludes("scripts/fetch-native-sdk-sources.js",
      [ "native-sycl-inputs", "probe-static-nvrtc", "build-native-sycl-sdk", "build-native-dpcpp-sdk", "build-native-release", "native-release-sdk-inputs" ]);
  });

  test("fetch creates roots.json accepted by offline preparer across linux, windows, compiler, and ROCm cohorts", linuxOnly, async (t) => {
    const callerEnv = { ...gitEnv(), GIT_DIR: "/wrong", GIT_CONFIG_COUNT: "1" };
    const { result, git, calls, fetches } = await assertFetchedGitCohort(t, "linux", sdkComponents("linux"), callerEnv);
    assert.ok(/^[0-9a-f]{64}$/.test(result.recipe.sha256) && result.recipe.files["scripts/prepare-native-sdk-sources.js"] && callerEnv.GIT_DIR === "/wrong");
    const realGit = fs.realpathSync(git);
    for (const call of calls) {
      assertFields(call.env, { GIT_NO_LAZY_FETCH: "1", GIT_CONFIG_NOSYSTEM: "1", GIT_CONFIG_GLOBAL: "/dev/null", GIT_DIR: undefined });
      assert.ok(call.deadline > Date.now() && call.git === realGit);
    }
    const inits = calls.filter((c) => c.args[0] === "init");
    assert.ok(inits.length === 8 && fetches.length === 8 && inits.every((c) => c.args.some((a) => a.startsWith("--template="))));
    assert.ok(fetches.every((c) => c.args.includes("--depth=1") && c.args.includes("--no-tags") && c.args.includes("--no-recurse-submodules")));

    for (const [ target, count, extraKeys ] of [[ "windows", 8, []], [ "compiler", 10, [ "vcIntrinsics", "spirvHeaders" ]]]) {
      const expected = sdkComponents(target), { roots, root } = await assertFetchedGitCohort(t, target, expected);
      assert.equal(Object.keys(roots).length, count);
      for (const k of extraKeys) { assert.ok(roots[k]); }
      assert.doesNotThrow(() => validateSourceRoots(roots, path.join(root, "prepared"), expected));
    }

    const rocmSelected = gitSourceComponents("rocm");
    assert.deepEqual(rocmSelected, {
      rocmLlvm: { revision: "27682a16360e33e37c4f3cc6adf9a620733f8fe1", patches: [ "rocm-comgr-llvm21.patch", "rocm-comgr-resources.patch" ]},
      clr: { revision: "5b591b2ff64aac4c1c08be879b0d5f89fd713d50", patches: []},
      hip: { revision: "993b610351d78993091c0057fcf67636169b7467", patches: []},
      rocr: { revision: "4e4d7abeb786e903ac2a46815ae2565de331cbd4", patches: []},
    });
    assertFields(origins, { rocmLlvm: "https://github.com/ROCm/llvm-project.git", clr: "https://github.com/ROCm/clr.git",
      hip: "https://github.com/ROCm/hip.git", rocr: "https://github.com/ROCm/ROCR-Runtime.git" });
    const rocmRes = (await assertFetchedGitCohort(t, "rocm", rocmSelected)).result;
    for (const file of [ "scripts/build-native-comgr-sdk.js", "scripts/build-native-rocm-host-runtime.js", "scripts/build-native-rocm-resources.js",
      "runtime/rocm-comgr-llvm21.patch", "runtime/rocm-comgr-resources.patch" ]) { assert.ok(rocmRes.recipe.files[file]); }
  });

  test("Git admission enforces target, canonical paths, opt-in, remote/shallow/recipe integrity, retries, and process-group kill", linuxOnly, async (t) => {
    const f = mockGit(t), env = gitEnv(), { run } = f;
    await assertRejectsEach(([ tgt, gitArg, outArg ]) => fetchSdkSources(tgt, gitArg, outArg, env, true, { run }), [
      [[ "unknown", f.git, f.output ], /SDK source target/ ], [[ "linux", "relative-git", f.output ], /absolute executable Git/ ],
      [[ "linux", f.git, "relative-output" ], /absolute executable Git/ ], [[ "linux", f.git + "\n", f.output ], /absolute executable Git/ ],
      [[ "linux", f.git, f.output + "\0" ], /absolute executable Git/ ],
    ]);
    assert.equal(fs.existsSync(f.output), false);

    const symTarget = path.join(f.root, "preserved"), keep = writeFile(path.join(symTarget, "keep"), "safe");
    fs.symlinkSync(symTarget, f.output, "dir");
    await assert.rejects(fetchSdkSources("linux", f.git, f.output, env, true, { run }), /new absolute directory/);
    assert.equal(fs.readFileSync(keep, "utf8"), "safe");

    await assertGitGuardSuite(t, "linux");
    assertCliFailure([ "linux", f.git, path.join(f.root, "cli-out") ]);

    const r = mockGit(t); let failures = 1;
    const recovered = await fetchSdkSources("hermes", r.git, r.output, env, true, {
      run: async (git, args, e, log, dl) => { if (args[2] === "fetch" && failures-- > 0) { throw new Error("transient fetch failure"); } return r.run(git, args, e, log, dl); },
      retryDelaysMs: [ 0, 0 ],
    });
    assert.ok(recovered.status === "PASS" && r.calls.filter((c) => c.args[2] === "fetch").length === 1);

    const childLog = path.join(f.root, "child.log");
    await assert.rejects(runGit(process.execPath, [ "-e", "process.stderr.write('fake git failure');process.exit(9)" ], process.env, childLog, Date.now() + 5000), /git failed \(9\)/);
    assert.match(fs.readFileSync(childLog, "utf8"), /fake git failure/);

    const pidFile = path.join(f.root, "descendant.pid"), timeoutLog = path.join(f.root, "timeout.log");
    const descendant = 'process.on("SIGTERM",()=>{});setInterval(()=>{},1000);';
    const leader = `const{spawn}=require("node:child_process"),fs=require("node:fs");const c=spawn(process.execPath,["-e",${JSON.stringify(descendant)}],{stdio:"ignore"});fs.writeFileSync(${JSON.stringify(pidFile)},String(c.pid));process.on("SIGTERM",()=>process.exit(0));setInterval(()=>{},1000);`;
    const deadline = Date.now() + 5000, pending = runGit(process.execPath, [ "-e", leader ], process.env, timeoutLog, deadline);
    while (Date.now() < deadline && !fs.existsSync(pidFile)) { await new Promise((resolve) => setTimeout(resolve, 20)); }
    const pid = Number(fs.readFileSync(pidFile, "utf8")); assert.ok(Number.isSafeInteger(pid) && pid > 0);
    await assert.rejects(pending, /10 minute SDK source component deadline exceeded/);
    let state;
    for (let attempt = 0; attempt < 50; attempt++) {
      try { const stat = fs.readFileSync(`/proc/${pid}/stat`, "utf8"); state = stat.slice(stat.lastIndexOf(")") + 2).split(" ")[0]; } catch { state = undefined; break; }
      if (state === "Z") { break; }
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    assert.ok(state === undefined || state === "Z", `descendant process state after timeout: ${state}`);
  });
});

describe("native controller source acquisition", linuxOnly, () => {
  test("AdaptiveCpp and Hermes source fetches reuse pins, scrub ambient Git/tar overrides, and enforce Git/CLI guards", async (t) => {
    const callerEnv = { ...gitEnv(), GIT_DIR: "/ambient/repo", GIT_CONFIG_COUNT: "1", GIT_CONFIG_KEY_0: "include.path",
      GIT_CONFIG_VALUE_0: "/ambient/config", TAR_OPTIONS: "--to-command=unsafe" };
    const { syclRevision, admitSyclSource } = require("../scripts/native-sycl-inputs");
    const f = await assertFetchedGitCohort(t, "acpp", { acpp: { revision: syclRevision }}, callerEnv), root = path.join(f.output, "roots/acpp");
    const patchText = [ "adaptivecpp-static.patch", "adaptivecpp-jit.patch" ].map((n) => fs.readFileSync(path.join(repo, "runtime", n), "utf8")).join("");
    assert.ok(origins["acpp"] === "https://github.com/AdaptiveCpp/AdaptiveCpp.git" && !fs.existsSync(path.join(root, "source")));
    assert.deepEqual(f.roots, { acpp: root });
    assert.deepEqual(Object.keys(f.result.recipe.files).sort(), [
      "runtime/adaptivecpp-jit.patch", "runtime/adaptivecpp-static.patch", "scripts/build-environment.js",
      "scripts/build-native-sycl-sdk.js", "scripts/build-source-inputs.js", "scripts/native-audit.js",
      "scripts/native-hcf.js", "scripts/native-jit-link.js", "scripts/native-resources.js",
      "scripts/native-sycl-inputs.js", "scripts/prepare-native-sdk-sources.js",
    ]);
    assert.ok(f.calls.every((c) => c.env["GIT_DIR"] === undefined && c.env["TAR_OPTIONS"] === undefined && c.env["GIT_CONFIG_GLOBAL"] === "/dev/null"));
    assertFields(callerEnv, { GIT_DIR: "/ambient/repo", TAR_OPTIONS: "--to-command=unsafe" });
    assert.equal(admitSyclSource("/source", "/output", true, (cmd, args) => {
      assert.equal(cmd, "git");
      return args.includes("rev-parse") ? syclRevision + "\n" : args.includes("diff") ? patchText : "";
    }).revision, syclRevision);
    await assertGitGuardSuite(t, "acpp");
    assertCliFailure([ "acpp", f.git, path.join(f.root, "cli-acpp"), "--allow-network" ], { PATH: process.env["PATH"], MOM_AOT_BUILD_ONLY: "0" }, /MOM_AOT_BUILD_ONLY=1/);

    const h = await assertFetchedGitCohort(t, "hermes", { hermes: hermesPins });
    assert.equal(origins["hermes"], "https://github.com/facebook/hermes.git");
    assert.deepEqual(h.roots, { hermes: path.join(h.output, "roots/hermes") });
    assert.deepEqual(Object.keys(h.result.recipe.files).sort(), [
      "runtime/hermes-clang-cl.patch", "runtime/hermes-host-rejections.patch",
      "scripts/build-environment.js", "scripts/build-native-hermes.js", "scripts/build-source-inputs.js",
    ]);
    await assertGitGuardSuite(t, "hermes");
    for (const extra of [[], [ "--allow-network", "unexpected" ]]) {
      const out = path.join(h.root, "hermes-cli-" + extra.length);
      assertCliFailure([ "hermes", h.git, out, ...extra ], gitEnv()); assert.equal(fs.existsSync(out), false);
    }
  });
});

describe("native NVRTC vendor-input acquisition", linuxOnly, () => {
  const { nvrtcPins, nvrtcCohortInfo } = require("../scripts/probe-static-nvrtc");
  const payloads = () => ({ nvrtc: Buffer.from("fixture NVRTC vendor input"), nvptxcompiler: Buffer.from("fixture PTX compiler vendor input") });
  const fetchFor = (data) => async (url) => { const b = url.includes("/cuda_nvrtc/") ? data.nvrtc : data.nvptxcompiler; return archiveResponse(url, 200, b, { "content-length": String(b.length) }); };
  const fetchCohort = (t, platform, { fetch, ...pins }) => fetchedArchives(t, fetchNvrtcArchives.bind(null, platform), verifyNvrtcArchives.bind(null, platform), { fetch, ...pins }, pins);

  test("pins qualified OS-specific vendor versions, Linux 12.6 compatibility cohort, and full network/offline guards", async (t) => {
    for (const [ platform, version, manifest, digest, installer ] of [
      [ "linux", "13.3.33", /\/redistrib_13\.3\.0\.json$/, "9e8f78278215babd1236b137252424ca7912c185bd093201f5d97f7dd763b74a", "install-nvrtc-current.sh" ],
      [ "windows", "13.1.115", /\/redistrib_13\.1\.1\.json$/, "4ddd5a1e34fd62bb41e78c0725edfbf5609f4ecedd7fe118eddf2148b097fc91", "install-dev.ps1" ],
      [ "linux-12.6", "12.6.85", /\/redistrib_12\.6\.3\.json$/, "a4289ba86f0deeccf4e1d94c58559eae4c8184fcb6eaade8fcab45584e6cf402" ],
    ]) {
      const pin = nvrtcPins[platform];
      assert.ok(pin.version === version && manifest.test(pin.manifest) && pin.archives.nvrtc.sha256 === digest && Object.isFrozen(pin) && Object.isFrozen(pin.archives.nvrtc));
      if (installer) { const src = fs.readFileSync(path.join(repo, "scripts", installer), "utf8"); assert.ok(src.includes(version) && src.includes(digest)); }
    }
    assert.ok(Object.isFrozen(nvrtcPins));

    const bytes = Buffer.from("fixture NVRTC 12.6 archive"), compatHashes = hashesOf({ nvrtc: bytes });
    const catalog = nvrtcArchiveCatalog("linux", compatHashes, "linux-12.6"), calls = [];
    assert.equal(catalog["nvrtc"]?.fileName, "cuda_nvrtc-linux-x86_64-12.6.85-archive.tar.xz");
    const compat = await fetchCohort(t, "linux", { cohort: "linux-12.6", hashes: compatHashes, fetch: mockArchiveFetch({ [catalog.nvrtc.url]: archiveBody(bytes) }, calls) });
    assert.ok(compat.result.target === "nvrtc-linux-12.6" && calls.length === 1);
    assert.deepEqual(Object.keys(compat.result.archives), [ "nvrtc" ]); assert.deepEqual(compat.verify(), compat.result);
    assert.throws(() => nvrtcArchiveCatalog("windows", undefined, "linux-12.6"), /not available/);
    assert.throws(() => nvrtcArchiveCatalog("linux", undefined, ""), /not available/);
    assert.throws(() => nvrtcCohortInfo("other"), /platform must be linux or windows/);
    assert.throws(() => nvrtcArchiveCatalog("linux", { ...compatHashes, nvptxcompiler: compatHashes.nvrtc }, "linux-12.6"), /exact pinned compiler archive cohort/);
    assert.equal(nvrtcArchiveCatalog("linux")["nvrtc"]?.fileName, "cuda_nvrtc-linux-x86_64-13.3.33-archive.tar.xz");

    const data = payloads(), hashes = hashesOf(data);
    for (const platform of [ "linux", "windows" ]) {
      const cat = nvrtcArchiveCatalog(platform, hashes), { result, verify } = await fetchCohort(t, platform, { hashes, fetch: fetchFor(data) });
      assertFields(result, { target: "nvrtc-" + platform, compiled: false, publicationQualified: false });
      assert.deepEqual(Object.keys(result.archives).sort(), [ "nvptxcompiler", "nvrtc" ]);
      for (const [ name, row ] of Object.entries(result.archives)) {
        assertPromotedArchive(row, data[name], cat[name]?.fileName, cat[name]?.url);
        assert.match(row.url, new RegExp(`^https://developer\\.download\\.nvidia\\.com/compute/cuda/redist/[^/]+/${platform}-x86_64/`));
      }
      assert.deepEqual(verify(), result);
      assert.deepEqual(Object.keys(result.recipe.files).sort(), [ "scripts/build-source-inputs.js", "scripts/probe-static-nvrtc.js" ]);
      assertCliNetworkPair(t, "nvrtc-" + platform);
    }

    const f = fixture(t);
    await assert.rejects(fetchNvrtcArchives("other", f.output, buildEnv(), true, {}), /target must be linux or windows/);
    await assert.rejects(fetchNvrtcArchives("linux", f.output, buildEnv(), true, { cohort: "", hashes: { nvrtc: hashes.nvrtc }}), /cohort is not available/);
    await assertBadCohortHashes(t, fetchNvrtcArchives.bind(null, "linux"),
      [{ nvrtc: { sha256: "0".repeat(64) }}, { ...hashes, injected: { sha256: "0".repeat(64) }}, { ...hashes, nvrtc: { sha256: "x" }}], /exact pinned compiler archive cohort/);
    await assertArchiveNetworkGuards(t, fetchNvrtcArchives.bind(null, "windows"), { hashes }, { maxCeiling: 320 << 20, maxTimeoutMs: 600000, downgradeHost: "developer.download.nvidia.com" });

    const rollbackCalls = [];
    await assertArchiveRollback(t, fetchNvrtcArchives.bind(null, "linux"),
      { hashes, fetch: mockArchiveFetch((url) => archiveResponse(url, 200, url.includes("/cuda_nvrtc/") ? "wrong bytes" : data.nvptxcompiler), rollbackCalls) }, /SHA256 differs/);
    assert.equal(rollbackCalls.length, 2);
    assertOfflineArchiveTamper(await fetchCohort(t, "linux", { hashes, fetch: fetchFor(data) }), "nvrtc");
    const cross = await fetchCohort(t, "linux", { hashes, fetch: fetchFor(data) });
    assert.throws(() => verifyNvrtcArchives("windows", cross.output, { hashes }), /only its receipt and pinned archive cohort/);
    assert.ok(nvrtcSourceRecipe().graph["scripts/probe-static-nvrtc.js"]);
  });
});

describe("native zstd and I/O archive acquisition", linuxOnly, () => {
  test("zstd archive acquisition binds producer pin/recipe and enforces cohort, network, CLI, and offline guards", async (t) => {
    const payload = Buffer.from("tiny synthetic zstd archive body; not an upstream archive\n");
    const hashes = hashesOf({ zstd: payload }), catalog = zstdArchiveCatalog(hashes), calls = [];
    const zstdFixture = (c) => fetchedArchives(t, fetchZstdArchive, verifyZstdArchive, { fetch: mockArchiveFetch({ [catalog.zstd.url]: archiveBody(payload) }, c), hashes });
    const f = await zstdFixture(calls), fetched = f.result;
    assertFields(zstdPin, { version: "1.5.7", sha256: "eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3" });
    assert.ok(Object.isFrozen(zstdPin) && zstdArchiveCatalog()["zstd"].url === "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz");
    assertFields(fetched, { target: "zstd", compiled: false, publicationQualified: false });
    assertPromotedArchive(fetched.archives["zstd"], payload, catalog["zstd"].fileName, catalog["zstd"].url);
    assert.deepEqual(calls, [ catalog.zstd.url ]);
    assert.deepEqual(verifyUnchanged(f), fetched);
    assertRecipe(fetched, zstdBuildRecipe); assert.deepEqual(zstdSourceRecipe(), zstdBuildRecipe());

    await assertBadCohortHashes(t, fetchZstdArchive, [{}, { zstd: { sha256: "x" }}, { ...hashes, injected: { sha256: "0".repeat(64) }}], /exact pinned archive cohort/);
    await assertArchiveNetworkGuards(t, fetchZstdArchive, { hashes }, { maxCeiling: 16 << 20, downgradeHost: "github.com", checkTimeout: false });
    assertCliNetworkPair(t, "zstd", true);
    await assertArchiveRollback(t, fetchZstdArchive, { fetch: async (url) => archiveResponse(url, 200, "wrong"), hashes }, /SHA256 differs/);
    assertOfflineArchiveTamper(await zstdFixture(), "zstd");
  });

  test("I/O archive acquisition handles approved redirects, verifies offline, and rejects faults/tampering", async (t) => {
    const data = { libuv: Buffer.from("test libuv source archive"), zlib: Buffer.from("test zlib source archive") };
    const { libuv, zlib } = ioArchiveUrls, pins = testIoPins(data), hashes = hashesOf(data), calls = [];
    const mockIoFetch = (c) => mockArchiveFetch({ [libuv]: archiveBody(data.libuv), [zlib]: archiveBody(data.zlib) }, c);
    const f = await fetchedArchives(t, fetchIoArchives, verifyIoArchives, { fetch: mockIoFetch(calls), pins }, { hashes });
    assert.deepEqual(calls, Object.values(ioArchiveUrls));
    assert.deepEqual(Object.keys(f.result.archives).sort(), [ "libuv", "zlib" ]);
    for (const [ name, row ] of Object.entries(f.result.archives)) { assertPromotedArchive(row, data[name]); }
    assert.ok(readJson(f.receipt).status === "PASS" && !fs.readdirSync(f.output).some((n) => n.includes("build") || n.includes("source")));
    assert.deepEqual(verifyUnchanged(f), f.result);
    assert.throws(() => verifyBuildArchives(f.output), /pinned archive cohort/);
    assert.throws(() => verifyIoArchives(f.output, { hashes: { other: { sha256: "0".repeat(64) }}}), /exact pinned libuv\/zlib/);
    assertCliFailure([ "verify-io", f.output ], {}, /metadata does not match the pinned libuv archive/);
    assertCliNetworkPair(t, "io");

    const mirror = "https://dist.libuv.org/dist/v1.51.0/mirror.tar.gz", asset = "https://release-assets.githubusercontent.com/example/zlib-1.3.1.tar.gz";
    assert.ok(zlib === "https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz" && ioPins.zlib.sha256 === "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23");
    const uvBody = archiveBody(data.libuv, {}), zlibBody = archiveBody(data.zlib, {});
    for (const [ routes, expected ] of [
      [{ [libuv]: redirectTo("/dist/v1.51.0/mirror.tar.gz"), [mirror]: uvBody, [zlib]: zlibBody }, [ libuv, mirror, zlib ]],
      [{ [libuv]: uvBody, [zlib]: redirectTo(asset), [asset]: zlibBody }, [ libuv, zlib, asset ]],
    ]) { const visited = []; await fetchIoArchives(fixture(t).output, buildEnv(), true, { pins, fetch: mockArchiveFetch(routes, visited) }); assert.deepEqual(visited, expected); }

    await assertArchiveNetworkGuards(t, fetchIoArchives, { pins }, { maxCeiling: 128 << 20, downgradeHost: "dist.libuv.org", checkRepoPath: true });
    for (const [ fetch, selectedPins, re ] of [
      [ async (url) => archiveResponse(url, 302, "", { location: "/again" }), pins, /redirect is missing or excessive/ ],
      [ async (url) => archiveResponse(url, 404, "missing"), pins, /complete response/ ],
      [ async (url) => ({ status: 200, url, headers: { get: () => null }, body: null }), pins, /complete response/ ],
      [ async (url) => archiveResponse(url, 200, "x", { "content-length": "1e9" }), pins, /invalid Content-Length/ ],
      [ mockIoFetch(), ioPins, /SHA256 differs from its pinned original/ ],
      [ async (url) => archiveResponse(url, 200, url === zlib ? "wrong zlib" : data.libuv), pins, /SHA256 differs from its pinned original/ ],
    ]) { await assertArchiveRollback(t, fetchIoArchives, { fetch, pins: selectedPins }, re); }
    assertOfflineArchiveTamper(await fetchedArchives(t, fetchIoArchives, verifyIoArchives, { fetch: mockIoFetch(), pins }, { hashes }), "zlib");
  });
});

describe("native SDK build-source archive acquisition", () => {
  const payloads = () => ({ llvm: Buffer.from("test LLVM 21 source archive"), openssl: Buffer.from("test OpenSSL 3.5.9 source archive") });
  const llvmAsset = "https://release-assets.githubusercontent.com/native-sdk/llvm-project-21.1.8.src.tar.xz";
  const opensslAsset = "https://release-assets.githubusercontent.com/native-sdk/openssl-3.5.9.tar.gz";
  const mockBuildFetch = (data, calls) => mockArchiveFetch({
    [buildArchiveUrls.llvm]: redirectTo(llvmAsset), [llvmAsset]: archiveBody(data.llvm),
    [buildArchiveUrls.openssl]: redirectTo(opensslAsset), [opensslAsset]: archiveBody(data.openssl),
  }, calls);
  const recipeFiles = [ "scripts/build-native-openssl.js", "scripts/build-source-inputs.js", "scripts/native-llvm-sdk.js" ];

  test("source archive receipts exclude downstream LLVM build policy", () => {
    assert.deepEqual(Object.keys(buildSourceRecipe().graph).sort(), recipeFiles);
  });

  test("fetches pinned LLVM/OpenSSL and Windows OpenSSL sources and verifies offline without restamping", linuxOnly, async (t) => {
    const data = payloads(), calls = [];
    const f = await fetchedArchives(t, fetchBuildArchives, verifyBuildArchives, { fetch: mockBuildFetch(data, calls), hashes: hashesOf(data) });
    assert.deepEqual(buildArchiveUrls, {
      llvm: "https://github.com/llvm/llvm-project/releases/download/llvmorg-21.1.8/llvm-project-21.1.8.src.tar.xz",
      openssl: "https://github.com/openssl/openssl/releases/download/openssl-3.5.9/openssl-3.5.9.tar.gz",
    });
    assert.deepEqual(calls, [ buildArchiveUrls.llvm, llvmAsset, buildArchiveUrls.openssl, opensslAsset ]);
    assertFields(f.result, { target: "build", status: "PASS", compiled: false });
    assertRows(Object.entries(f.result.archives), ([ name, row ]) =>
      assertPromotedArchive(row, data[name], name === "llvm" ? archiveName : `openssl-${opensslPin.version}.tar.gz`, buildArchiveUrls[name]));
    const receipt = readJson(f.receipt);
    assert.ok(receipt.status === "PASS" && (fs.statSync(f.receipt).mode & 0o222) === 0);
    assert.deepEqual(Object.keys(receipt.recipe.files).sort(), recipeFiles);
    assert.ok(archiveSha256 === "4633a23617fa31a3ea51242586ea7fb1da7140e426bd62fc164261fe036aa142" &&
      opensslPin.sha256 === "603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a" && verifyUnchanged(f).status === "PASS");

    const wBytes = Buffer.from("fixture Windows OpenSSL 3.5.9 archive"), wHashes = hashesOf({ openssl: wBytes }), wCalls = [];
    const wFetch = mockArchiveFetch({ [buildArchiveUrls.openssl]: archiveBody(wBytes) }, wCalls);
    const wf = await fetchedArchives(t, fetchWindowsOpenSslArchives, verifyWindowsOpenSslArchives, { fetch: wFetch, hashes: wHashes, timeoutMs: 5000 });
    const wReceipt = readJson(wf.receipt), wArchive = wf.result.archives["openssl"];
    assert.deepEqual(wCalls, [ buildArchiveUrls.openssl ]);
    assert.deepEqual(Object.keys(wReceipt).sort(), [ "archives", "buildOnly", "compiled", "fetcherSha256", "networked", "publicationQualified", "recipe", "status", "target", "version" ]);
    assertFields(wReceipt, { target: "windows-openssl", networked: true, buildOnly: true, publicationQualified: false, compiled: false });
    assertRecipe(wReceipt, opensslBuildRecipe);
    assertPromotedArchive(wArchive, wBytes, `openssl-${opensslPin.version}.tar.gz`, buildArchiveUrls.openssl);
    assert.equal(fs.statSync(wf.receipt).mode & 0o222, 0);
    assert.deepEqual(verifyUnchanged(wf), wf.result);

    const denied = path.join(wf.root, "network-denied");
    await assert.rejects(fetchWindowsOpenSslArchives(denied, buildEnv(), false, { fetch: wFetch, hashes: wHashes }), /explicit --allow-network/);
    assert.ok(wCalls.length === 1 && !fs.existsSync(denied));
    rewriteReadOnly(wArchive.path, Buffer.alloc(wBytes.length, 0x58)); assert.throws(wf.verify, /digest differs from its pin/);
  });

  test("preserves valid historical provenance while rejecting malformed recipes, raced rewrites, network violations, and tampering", linuxOnly, async (t) => {
    const data = payloads(), hashes = hashesOf(data);
    await assertArchiveNetworkGuards(t, fetchBuildArchives, { hashes }, { maxCeiling: 192 << 20, downgradeHost: "release-assets.githubusercontent.com", checkTimeout: false });
    await assertBadCohortHashes(t, fetchBuildArchives, [{ llvm: { sha256: "x" }, openssl: { sha256: "0".repeat(64) }}], /exact pinned LLVM\/OpenSSL/);

    const llvm = "https://release-assets.githubusercontent.com/native-sdk/llvm", openssl = "https://release-assets.githubusercontent.com/native-sdk/openssl";
    await assertArchiveRollback(t, fetchBuildArchives, {
      hashes, fetch: mockArchiveFetch({ [buildArchiveUrls.llvm]: redirectTo(llvm), [llvm]: archiveBody(data.llvm, {}),
        [buildArchiveUrls.openssl]: redirectTo(openssl), [openssl]: archiveBody(Buffer.from("wrong OpenSSL bytes"), {}) }),
    }, /SHA256 differs from its pinned original: openssl/);

    const build = (options) => fetchedArchives(t, fetchBuildArchives, verifyBuildArchives, { fetch: mockBuildFetch(data), hashes, ...options });
    assertOfflineArchiveTamper(await build(), "llvm", true);

    const hist = await build(), historicalSha = "363a8dea6258dc5714b3cdde05065e1f12f729f9de1f5df25989e9a259ec5fc8";
    editJson(hist.receipt, (r) => { r.fetcherSha256 = historicalSha; });
    assert.equal(verifyUnchanged(hist).fetcherSha256, historicalSha);
    rewriteReadOnly(readJson(hist.receipt).archives.llvm.path, "changed");
    assert.throws(hist.verify, /metadata does not match|digest differs from its pin/);

    const current = buildSourceRecipe(), staleOut = await build({ recipe: () => ({ ...current, graph: { ...current.graph, "scripts/build-native-openssl.js": "0".repeat(64) }}) });
    assert.equal(verifyUnchanged(staleOut).recipe.files["scripts/build-native-openssl.js"], "0".repeat(64));

    for (const [ mutate, rehash ] of [
      [ (files) => { files["scripts/build-native-openssl.js"] = "not-a-hash"; }, true ],
      [ (files) => { delete files["scripts/build-native-openssl.js"]; }, true ],
      [ (files) => { files["unexpected.js"] = "a".repeat(64); }, true ],
      [ (files) => { files["scripts/build-native-openssl.js"] = "0".repeat(64); }, false ],
    ]) {
      const invalid = await build();
      editJson(invalid.receipt, ({ recipe }) => { mutate(recipe.files); if (rehash) { recipe.sha256 = sha256(JSON.stringify({ files: {}, graph: recipe.files })); } });
      assert.throws(invalid.verify, /stale builder recipe provenance/);
    }

    const raced = await build(), racedOrig = fs.readFileSync(raced.receipt), racedStat = fs.statSync(raced.receipt);
    assert.throws(() => raced.verify({
      recipe: () => { fs.chmodSync(raced.receipt, 0o644); fs.writeFileSync(raced.receipt, racedOrig); fs.utimesSync(raced.receipt, racedStat.atime, racedStat.mtime); fs.chmodSync(raced.receipt, 0o444); return buildSourceRecipe(); },
    }), /fetch receipt changed during verification/);
    assert.deepEqual(fs.readFileSync(raced.receipt), racedOrig);

    assertCliNetworkPair(t, "build");
    assertCliFailure([ "verify-build", staleOut.output ], {}, /receipt metadata does not match the pinned llvm archive/);
  });
});

describe("trusted pinned archive-cohort API and Windows host-SDK cohort", () => {
  const hostSupported = { skip: ![ "linux", "win32" ].includes(process.platform) };

  test("acquires static exact-pin cohort, retries transient failures, and enforces leaf/no-clobber/recipe bounds", hostSupported, async (t) => {
    const f = fixture(t), bytes = Buffer.from("pinned Windows SDK package"), calls = [];
    const cohort = pinnedArchiveFixture(bytes, mockArchiveFetch(archiveBody(bytes), calls));
    const result = await fetchArchiveCohort(f.output, buildEnv(), true, cohort);
    const receipt = readJson(f.receipt), archive = receipt.archives["payload"];
    assert.ok(calls.length === 1 && result.target === "windows-sdk-supplemental");
    assertRecipe(receipt, cohort.recipeFor); assert.deepEqual(archive, result.archives["payload"]);
    assertPromotedArchive(archive, bytes, "fixture.vsix");
    assert.ok((fs.statSync(f.receipt).mode & 0o222) === 0 && fs.statSync(f.receipt).nlink === 1 && fs.statSync(archive.path).nlink === 1);
    assert.deepEqual(fs.readdirSync(f.output).sort(), [ "fetch.json", "fixture.vsix" ]);

    const broken = () => new ReadableStream({ start(c) { c.enqueue(bytes.subarray(0, 3)); c.error(new Error("reset")); } });
    const responses = [ () => { throw new TypeError("fetch failed"); }, (url) => ({ ...archiveResponse(url, 200, bytes), body: broken() }), (url) => archiveResponse(url, 429, "slow down") ];
    let flakyCalls = 0;
    const recovered = await fetchArchiveCohort(fixture(t).output, buildEnv(), true, {
      ...pinnedArchiveFixture(bytes, async (url) => responses[flakyCalls++] ? responses[flakyCalls - 1](url) : archiveResponse(url, 200, bytes)),
      retryDelaysMs: [ 0, 0, 0 ],
    });
    assert.ok(flakyCalls === 4 && fs.readFileSync(recovered.archives["payload"].path).compare(bytes) === 0);

    for (const [ status, body, attempts, match ] of [[ 503, bytes, 3, /HTTP 503/ ], [ 200, Buffer.from("other bytes"), 1, /SHA256 differs/ ]]) {
      let count = 0;
      await assertArchiveRollback(t, fetchArchiveCohort, { ...pinnedArchiveFixture(bytes, async (url) => { count++; return archiveResponse(url, status, body); }), retryDelaysMs: [ 0, 0 ]}, match);
      assert.equal(count, attempts);
    }

    const changed = Buffer.from("different bytes");
    const mismatch = new RegExp(`SHA256 differs from its pinned original: payload \\(expected SHA256 ${sha256(bytes)}, actual SHA256 ${sha256(changed)}, downloaded ${changed.length} bytes\\)`);
    await assertArchiveNetworkGuards(t, (out, env, allow, opts) => fetchArchiveCohort(out, env, allow, pinnedArchiveFixture(bytes, opts.fetch, opts)),
      {}, { downgradeHost: "download.visualstudio.microsoft.com" });
    await assertArchiveRollback(t, fetchArchiveCohort, pinnedArchiveFixture(bytes, async (url) => archiveResponse(url, 200, changed)), mismatch);
    await assertArchiveRollback(t, fetchArchiveCohort, pinnedArchiveFixture(bytes, async (url) => archiveResponse(url, 200, bytes, { "content-length": "1e3" })), /Content-Length/);

    let untouchedCalls = 0;
    const okFetch = async (url) => { untouchedCalls++; return archiveResponse(url, 200, bytes); };
    for (const fileName of [ ".", "..", "nested/payload.vsix", "nested\\payload.vsix", "NUL.msi", "con.cab", "COM1.zip", "LPT9", "AUX.data", "PRN.tar", "file." ]) {
      await assertArchiveRollback(t, fetchArchiveCohort, pinnedArchiveFixture(bytes, okFetch, { fileName }), /exact pinned archive cohort/);
    }
    const dupCohort = pinnedArchiveFixture(bytes, okFetch);
    dupCohort.specs = { first: dupCohort.specs.payload, second: { ...dupCohort.specs.payload }};
    dupCohort.pins = { first: dupCohort.pins.payload, second: { ...dupCohort.pins.payload }};
    await assertArchiveRollback(t, fetchArchiveCohort, dupCohort, /unique safe leaf names/);
    assert.equal(untouchedCalls, 0);

    let rbCalls = 0;
    const rbCohort = pinnedArchiveFixture(bytes, async (url) => archiveResponse(url, 200, ++rbCalls === 1 ? bytes : "wrong bytes"));
    rbCohort.specs = { first: { ...rbCohort.specs.payload, fileName: "first.zip" }, second: { ...rbCohort.specs.payload, fileName: "second.zip" }};
    rbCohort.pins = { first: rbCohort.pins.payload, second: rbCohort.pins.payload };
    await assertArchiveRollback(t, fetchArchiveCohort, rbCohort, /SHA256 differs/); assert.equal(rbCalls, 2);

    const race = fixture(t), foreign = path.join(race.output, "fixture.vsix");
    await assert.rejects(fetchArchiveCohort(race.output, buildEnv(), true, pinnedArchiveFixture(bytes, async (url) => {
      fs.writeFileSync(foreign, "preserve me", { flag: "wx" }); return archiveResponse(url, 200, bytes);
    })), /EEXIST/);
    assert.ok(fs.readFileSync(foreign, "utf8") === "preserve me" && !fs.existsSync(race.receipt));

    const version = { ch: "a" }, driftCohort = pinnedArchiveFixture(bytes, async (url) => { version.ch = "b"; return archiveResponse(url, 200, bytes); });
    driftCohort.recipeFor = () => ({ files: {}, graph: { "fixture.js": version.ch.repeat(64) }});
    await assertArchiveRollback(t, fetchArchiveCohort, driftCohort, /recipe changed/);
  });

  test("Windows host-SDK lock binds selected roots, origins, MSI CAB relations, and 42-payload verification", async (t) => {
    const lock = windowsHostSdkCatalog(), catalog = windowsHostSdkArchiveCatalog();
    assert.ok(lock.target === "windows-host" && lock.sourceCatalog.publisherAuthenticated === false);
    assert.deepEqual([ Object.keys(lock.packages).length, Object.keys(lock.cabinets).length, Object.keys(lock.msiCabinets).length, lock.selections.length, Object.keys(catalog).length ], [ 14, 28, 9, 19, 42 ]);
    assert.deepEqual(lock.roots, [ "sdk/include/ucrt", "sdk/include/shared", "sdk/include/um", "sdk/include/winrt", "sdk/lib/ucrt", "sdk/lib/um", "msvc/include", "msvc/lib" ]);
    assert.ok(!Object.keys(lock.packages).some((k) => k.includes("Tools")) && lock.selections.every((r) => lock.packages[r.package]));
    assert.equal(new Set(lock.selections.map((r) => r.destinationPrefix.split("/").slice(0, 2).join("/"))).size, 4);
    for (const [ dest, src ] of [
      [ "msvc/lib/oldnames.lib", "Contents/VC/Tools/MSVC/14.44.35207/lib/onecore/x64/oldnames.lib" ],
      [ "msvc/lib/comsuppw.lib", "Contents/VC/Tools/MSVC/14.44.35207/lib/x64/comsuppw.lib" ],
      [ "msvc/lib/delayimp.lib", "Contents/VC/Tools/MSVC/14.44.35207/lib/x64/delayimp.lib" ],
    ]) { assert.equal(lock.selections.find((r) => r.destinationPrefix === dest)?.sourcePrefix, src); }
    assert.deepEqual(lock.selections.filter((r) => r.package === "windows-sdk-store-libs-x86").map((r) => [ r.sourcePrefix, r.destinationPrefix ]),
      [[ "Program Files/Windows Kits/10/Lib/10.0.26100.0/um/x64", "sdk/lib/um" ]]);
    for (const [ msiKey, relations ] of Object.entries(lock.msiCabinets)) {
      assert.equal(lock.packages[msiKey]?.format, "msi");
      for (const rel of relations) { const cab = lock.cabinets[rel.cabinet]; assert.ok(cab?.msiKey === msiKey && cab.diskId === rel.diskId); }
    }
    for (const row of Object.values(catalog)) { assert.equal(new URL(row.url).origin, "https://download.visualstudio.microsoft.com"); }
    assert.throws(() => windowsHostSdkArchiveCatalog({ ...Object.fromEntries(Object.keys(catalog).map((k) => [ k, { sha256: "a".repeat(64) }])), injected: { sha256: "b".repeat(64) }}), /exact pinned package\/CAB cohort/);

    if (process.platform !== "linux") { return; }
    const payload = Buffer.from("synthetic Windows host SDK archive fixture\n"), hashes = Object.fromEntries(Object.keys(catalog).map((k) => [ k, { sha256: sha256(payload) }])), calls = [];
    const f = await fetchedArchives(t, fetchWindowsHostSdkArchives, verifyWindowsHostSdkArchives, { hashes, fetch: mockArchiveFetch(archiveBody(payload), calls) });
    assertFields(f.result, { target: "windows-host", compiled: false, publicationQualified: false });
    assert.ok(Object.keys(f.result.archives).length === 42 && calls.length === 42);
    assert.deepEqual(fs.readdirSync(f.output).sort(), [ "fetch.json", ...Object.values(catalog).map((r) => r.fileName) ].sort());
    for (const [ k, row ] of Object.entries(f.result.archives)) { assertPromotedArchive(row, payload, catalog[k].fileName); }
    assertFields(f.verify(), { target: "windows-host", status: "PASS" });
    assert.equal(fs.statSync(f.receipt).mode & 0o222, 0);

    const g = fixture(t); let badCalls = 0;
    await assert.rejects(fetchWindowsHostSdkArchives(g.output, buildEnv(), false), /explicit --allow-network/);
    await assert.rejects(fetchWindowsHostSdkArchives(g.output, buildEnv(), true, {
      hashes, fetch: async () => { badCalls++; return archiveResponse("https://attacker.example/payload", 200, payload); },
    }), /response left its approved HTTPS origin/);
    assert.ok(badCalls === 1 && !fs.existsSync(g.output));
    assertCliNetworkPair(t, "windows-host-sdk");
  });
});
