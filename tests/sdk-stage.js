"use strict";

// scripts/ci/sdk-stage.js: stage archives packed, published and restored through a stub gh, with planted faults.
const {
  test, describe, assert, fs, path, spawnSync, repo, expectRun, fixtureTests, plainTempDir, readJson, sha256,
  withEnv, writeFiles,
} = require("./common/host-test");
const sdk = require("../scripts/ci/sdk-stage");

const compiler = spawnSync("cc", [ "--version" ]).status === 0 && spawnSync("nm", [ "--version" ]).status === 0;
const upload = { "llvm-sources": "native-llvm21-state-@-sources.tar", "zstd-sdk": "native-linux-zstd-sdk-@.tar" };

/** @param {string} work */
function elfCompiler(work) {
  return (/** @type {string} */ symbol, name = "x") => {
    fs.writeFileSync(path.join(work, name + ".c"), `int ${symbol} = 1;\n`);
    expectRun("cc", [ "-c", name + ".c", "-o", name + ".o" ], { cwd: work });
    return fs.readFileSync(path.join(work, name + ".o"));
  };
}

/** A temp workspace with a stub gh that serves and records releases under store/<tag>/.
 * @param {import("node:test").TestContext} t */
function fixture(t) {
  const temp = plainTempDir(t, "mom-sdk-stage-test-"), bin = path.join(temp, "bin"), store = path.join(temp, "store");
  for (const dir of [ bin, store, path.join(temp, "runner") ]) { fs.mkdirSync(dir); }
  // gh api .../releases/tags/T: 404 or "name sha256:hex" rows; release download T --repo R --pattern N --dir D;
  // release create T ...; release upload T FILE --repo R.
  fs.writeFileSync(path.join(bin, "gh"), `#!/bin/sh
printf '%s ' "$@" >> '${temp}/gh.log'; printf '\\n' >> '${temp}/gh.log'
store='${store}'
case "$1 $2" in
  "api "*) tag="\${2##*/}"; [ -d "$store/$tag" ] || { echo 'gh: Not Found (HTTP 404)' >&2; exit 1; }
    for f in "$store/$tag"/*; do [ -f "$f" ] && echo "\${f##*/} sha256:$(sha256sum "$f" | cut -d' ' -f1)"; done; exit 0 ;;
  "release download") cp "$store/$3/$7" "$9/" ;;
  "release create") mkdir "$store/$3" ;;
  "release upload") cp "$4" "$store/$3/" ;;
  *) exit 2 ;;
esac
`, { mode: 0o755 });
  const runner = path.join(temp, "runner"), output = path.join(temp, "output");
  /** @param {string} stage @param {Record<string, string>} [extra] @returns {NodeJS.ProcessEnv} */
  const env = (stage, extra = {}) => {
    fs.writeFileSync(output, "");
    return { PATH: bin + path.delimiter + (process.env["PATH"] || ""), RUNNER_TEMP: runner, GITHUB_OUTPUT: output, GITHUB_REPOSITORY: "owner/repo",
      GITHUB_SHA: "0123456789abcdef0123456789abcdef01234567", MOM_NATIVE_CI_SUFFIX: "ci", NATIVE_JOB_STAGE: stage,
      NATIVE_JOB_UPLOAD: upload[/** @type {keyof typeof upload} */ (stage)], NATIVE_JOB_OUTPUTS: JSON.stringify({ bundle_sha256: "a".repeat(64) }), ...extra };
  };
  /** A stage tar with a receipt naming a repository file, plus `members` (path -> contents).
   * @param {string} stage @param {Record<string, string | Buffer>} [members] */
  const stageFile = (stage, members = {}) => {
    const tree = fs.mkdtempSync(path.join(temp, "tree-")), file = path.join(runner, upload[/** @type {keyof typeof upload} */ (stage)].replace("@", "ci"));
    const all = { "sdk/result.json": JSON.stringify({ recipe: { files: { "scripts/ci/job.js": "x" }, graph: {}}, tool: repo + "/scripts/pins.json" }),
      "sdk/README": "readme\n", ...members };
    writeFiles(tree, all);
    fs.rmSync(file, { force: true });
    expectRun("tar", [ "--create", "--file", file, "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner", "-C", tree, "sdk" ]);
    return file;
  };
  const outputs = () => Object.fromEntries(fs.readFileSync(output, "utf8").split("\n").filter(Boolean).map(line => line.split(/[=](.*)/s).slice(0, 2)));
  const calls = () => fs.existsSync(path.join(temp, "gh.log")) ? fs.readFileSync(path.join(temp, "gh.log"), "utf8").split("\n").filter(Boolean) : [];
  const dir = path.join(runner, "sdk-stage");
  const packed = (/** @type {string} */ stage) => readJson(path.join(dir, stage + ".entry.json"));
  /** Start a new pack with a clean staging directory. @param {string} stage */
  const pack = (stage, extra = {}, members = {}, stages = {}) => {
    fs.rmSync(dir, { recursive: true, force: true });
    stageFile(stage, members);
    return sdk.pack(env(stage, extra), { format: "mom-sdk-lock-v1", stages });
  };
  const publish = (/** @type {string} */ stage) => sdk.publish(dir, env(stage), { format: "mom-sdk-lock-v1", stages: {}});
  /** Pack a stage, publish it to the stub store and return its lock. @param {string} stage */
  const stored = async (stage, extra = {}, members = {}) => {
    await pack(stage, extra, members);
    publish(stage);
    const written = readJson(path.join(runner, "sdk.lock.json"));
    fs.rmSync(dir, { recursive: true });
    return written;
  };
  return { temp, runner, store, dir, env, stageFile, outputs, calls, packed, pack, publish, stored };
}

const stageTest = fixtureTests({}, fixture);

describe("SDK stages", { skip: process.platform !== "linux" && "Linux GNU tar and /bin/sh stub fixture" }, () => {
  stageTest("a packed stage restores the same files and outputs, and the key binds receipts and the job", async f => {
    const lock = await f.stored("llvm-sources"), entry = lock.stages["llvm-sources"];
    assert.equal(entry.release, "sdk-llvm-sources-" + entry.key.slice(0, 16));
    assert.ok(entry.bindings["scripts/ci/job.js"] && entry.bindings["scripts/pins.json"] && entry.bindings["job:llvm-sources"]);
    assert.ok(entry.bindings[".github/workflows/native-job.yml"] && !entry.bindings["scripts/ci/sdk-stage.js"]);
    assert.equal(entry.reproducible, null);
    const original = fs.readFileSync(path.join(f.runner, "native-llvm21-state-ci-sources.tar"));
    fs.rmSync(path.join(f.runner, "native-llvm21-state-ci-sources.tar"));
    assert.equal(await sdk.restore(f.env("llvm-sources"), lock), 0);
    assert.deepEqual(fs.readFileSync(path.join(f.runner, "native-llvm21-state-ci-sources.tar")), original);
    assert.deepEqual(f.outputs(), { restored: "true", json: JSON.stringify({ bundle_sha256: "a".repeat(64), sdk_key: entry.key }) });
  });

  stageTest("the same inputs pack to the same archive bytes", async f => {
    const first = (await f.stored("llvm-sources")).stages["llvm-sources"];
    await f.pack("llvm-sources");
    const second = f.packed("llvm-sources");
    assert.deepEqual(second.assets, first.assets);
    assert.equal(second.archiveSha256, first.archiveSha256);
  });

  stageTest("a changed binding, a changed or rebuilt needed job, or no entry builds the stage", async (f, t) => {
    const lock = await f.stored("llvm-sources"), entry = lock.stages["llvm-sources"];
    const miss = async (/** @type {any} */ value, /** @type {NodeJS.ProcessEnv} */ env, /** @type {RegExp} */ reason) => {
      const lines = /** @type {string[]} */ ([]), log = t.mock.method(console, "log", (/** @type {string} */ line) => { lines.push(line); });
      assert.equal(await sdk.restore(env, { format: "mom-sdk-lock-v1", stages: value ? { "llvm-sources": value } : {}}), 3);
      log.mock.restore();
      assert.deepEqual(f.outputs(), { restored: "false" });
      assert.match(lines.join("\n"), reason);
    };
    await miss(undefined, f.env("llvm-sources"), /no stored stage/);
    const changed = { ...entry, bindings: { ...entry.bindings, "scripts/ci/job.js": "0".repeat(64) }};
    await miss({ ...changed, key: sdk.stageKey(changed), release: "sdk-llvm-sources-" + sdk.stageKey(changed).slice(0, 16) }, f.env("llvm-sources"), /changed since it was stored: scripts\/ci\/job\.js/);
    const needs = (/** @type {string} */ json) => f.env("llvm-sources", { NATIVE_JOB_STAGE_DEPS: JSON.stringify({ "llvm-sources": { outputs: { json }}}) });
    const withDep = { ...entry, deps: { "llvm-sources": "b".repeat(64) }}, key = sdk.stageKey(withDep);
    const depEntry = { ...withDep, key, release: "sdk-llvm-sources-" + key.slice(0, 16) };
    await miss(depEntry, needs(JSON.stringify({ sdk_key: "c".repeat(64) })), /needed jobs differ or were rebuilt: llvm-sources/);
    await miss(depEntry, needs(JSON.stringify({ bundle_sha256: "d".repeat(64) })), /needed jobs differ or were rebuilt: llvm-sources/);
    assert.equal(f.calls().filter(line => line.startsWith("release download")).length, 0, "a miss downloads nothing");
  });

  stageTest("restore refuses planted faults and leaves no files behind", async f => {
    const lock = await f.stored("llvm-sources"), entry = lock.stages["llvm-sources"], file = path.join(f.runner, "native-llvm21-state-ci-sources.tar");
    const all = [ "stage.json", "manifest.json", "licence.json", "THIRD-PARTY-NOTICES.txt", "files/native-llvm21-state-ci-sources.tar" ];
    const asset = path.join(f.store, entry.release, entry.assets[0].name), pristine = fs.readFileSync(asset);
    /** @param {(dir: string) => string[]} change @param {RegExp} expected */
    const fault = async (change, expected) => {
      fs.writeFileSync(asset, pristine);
      const dir = fs.mkdtempSync(path.join(f.temp, "plant-"));
      expectRun("sh", [ "-c", 'zstd -dcq "$0" | tar -x -C "$1"', asset, dir ]);
      const members = change(dir);
      fs.rmSync(asset);
      expectRun("sh", [ "-c", 'd="$0"; o="$1"; shift; tar --create --format=posix --no-recursion --mtime=@0 --owner=0 --group=0 -C "$d" -- "$@" | zstd -q -o "$o"', dir, asset, ...members ]);
      const bytes = fs.readFileSync(asset), planted = structuredClone(lock);
      planted.stages["llvm-sources"].assets = [{ name: entry.assets[0].name, bytes: bytes.length, sha256: sha256(bytes) }];
      fs.rmSync(file, { force: true });
      await assert.rejects(sdk.restore(f.env("llvm-sources"), planted), expected);
      assert.equal(fs.existsSync(file), false, "a refused restore leaves no stage file");
    };
    const edit = (/** @type {string} */ dir, /** @type {(record: any) => void} */ change) => {
      const record = readJson(path.join(dir, "stage.json")); change(record);
      fs.writeFileSync(path.join(dir, "stage.json"), JSON.stringify(record));
    };
    // A changed byte in the release asset itself is caught before anything is unpacked.
    fs.writeFileSync(asset, Buffer.concat([ pristine.subarray(0, 100), Buffer.from([ (pristine[100] || 0) ^ 1 ]), pristine.subarray(101) ]));
    fs.rmSync(file, { force: true });
    await assert.rejects(sdk.restore(f.env("llvm-sources"), lock), /Stored asset differs from the lock/);
    await fault(dir => { fs.appendFileSync(path.join(dir, all[4] || ""), "x"); return all; }, /member differs from the lock: files\//);
    await fault(() => all.slice(0, 4), /lacks files\/native-llvm21-state-ci-sources\.tar/);
    await fault(dir => { fs.writeFileSync(path.join(dir, "extra"), ""); return [ ...all, "extra" ]; }, /unexpected member: extra/);
    await fault(() => [ ...all, "files/native-llvm21-state-ci-sources.tar" ], /unexpected member: files\/native-llvm21-state-ci-sources\.tar/);
    await fault(dir => { fs.rmSync(path.join(dir, all[4] || "")); fs.symlinkSync("/etc/passwd", path.join(dir, all[4] || "")); return all; }, /unexpected member.*\(symlink\)/);
    await fault(dir => { fs.mkdirSync(path.join(dir, "sub")); return [ ...all, "sub" ]; }, /unexpected member: sub \(dir\)/);
    await fault(dir => { edit(dir, record => { record.stage = "zstd-sdk"; }); return all; }, /belongs to another stage or key \(stage\)/);
    await fault(dir => { edit(dir, record => { record.key = "e".repeat(64); }); return all; }, /belongs to another stage or key \(key\)/);
    await fault(dir => { fs.appendFileSync(path.join(dir, "manifest.json"), " "); return all; }, /member differs from the lock: manifest\.json/);
    await fault(dir => { fs.appendFileSync(path.join(dir, "licence.json"), " "); return all; }, /archive differs from the lock/);
    // The lock entry itself is checked before any of its names reach gh or a path.
    for (const broken of [{ ...entry, key: "f".repeat(64) }, { ...entry, release: "sdk-llvm-sources-../x" },
      { ...entry, assets: [{ ...entry.assets[0], name: "../x" }]}, { ...entry, stage: "zstd-sdk" }]) {
      await assert.rejects(sdk.restore(f.env("llvm-sources"), { format: "mom-sdk-lock-v1", stages: { "llvm-sources": broken }}), /malformed entry/);
    }
    fs.writeFileSync(asset, pristine); fs.writeFileSync(file, "present");
    await assert.rejects(sdk.restore(f.env("llvm-sources"), lock), /EEXIST/);
    assert.equal(fs.readFileSync(file, "utf8"), "present", "restore never overwrites a file");
  });

  stageTest("a stage keyed on a needed stage restores after it, and packing needs identified jobs", async f => {
    const base = (await f.stored("llvm-sources")).stages["llvm-sources"];
    const needs = JSON.stringify({ "zstd-sources": { result: "success", outputs: { json: JSON.stringify({ sdk_key: base.key }) }}});
    const lock = await f.stored("zstd-sdk", { NATIVE_JOB_STAGE_DEPS: needs });
    assert.deepEqual(lock.stages["zstd-sdk"].deps, { "zstd-sources": base.key });
    fs.rmSync(path.join(f.runner, "native-linux-zstd-sdk-ci.tar"));
    assert.equal(await sdk.restore(f.env("zstd-sdk", { NATIVE_JOB_STAGE_DEPS: needs }), lock), 0);
    const missing = JSON.stringify({ "zstd-sources": { outputs: { json: "{}" }}});
    await assert.rejects(f.pack("zstd-sdk", { NATIVE_JOB_STAGE_DEPS: missing }), /needs jobs without a stage key or manifest: zstd-sources/);
    assert.deepEqual(sdk.depIdentities(JSON.stringify({ a: { outputs: { json: JSON.stringify({ manifest_sha256: "1".repeat(64) }) }}})), { a: "manifest:" + "1".repeat(64) });
  });

  test("the licence gate refuses vendor files and undeclared Intel runtime or copyleft code", { skip: !compiler && "needs cc and nm" }, async t => {
    const f = fixture(t), work = fs.mkdtempSync(path.join(f.temp, "elf-"));
    const object = elfCompiler(work);
    const intel = object("__intel_fast_memcpy", "intel"), cudart = object("__cudart_init", "cudart"), plain = object("plain_symbol", "plain");
    expectRun("ar", [ "rcs", "libnuma.a", "plain.o" ], { cwd: work });
    const archive = fs.readFileSync(path.join(work, "libnuma.a"));
    const binary = (/** @type {Record<string, string | Buffer>} */ members) => {
      return f.pack("llvm-sources", {}, Object.fromEntries(Object.entries(members).map(([ name, data ]) => [ "sdk/" + name, data ])));
    };
    await binary({ "lib/plain.o": plain, "bin/tool": plain });
    await assert.rejects(binary({ "bin/tool": intel }), /Intel compiler runtime code in native-llvm21-state-ci-sources\.tar:sdk\/bin\/tool/);
    await assert.rejects(binary({ "lib/x.o": cudart }), /vendor toolchain file .*x\.o \(CUDA runtime code\)/);
    await assert.rejects(binary({ "lib/libcudart_static.a": archive }), /vendor toolchain file .*libcudart_static\.a/);
    await assert.rejects(binary({ "doc/EULA.txt": "NVIDIA CUDA Licensed Deliverables\n" }), /NVIDIA Licensed Deliverables/);
    await assert.rejects(binary({ "lib/libnuma.a": archive }), /undeclared copyleft library .*libnuma\.a/);
    const scanned = await sdk.scanTar(path.join(f.runner, "native-llvm21-state-ci-sources.tar"), { licence: true });
    assert.deepEqual(scanned.findings.copyleft, [ "sdk/lib/libnuma.a" ]);
    sdk.licenceGate("linux-llvm", { vendor: [], intelRuntime: [ "x:bin/clang" ], copyleft: []});
    assert.throws(() => sdk.licenceGate("linux-llvm", { vendor: [], intelRuntime: [], copyleft: [ "x:lib/libnuma.a" ]}), /undeclared copyleft/);
  });

  test("a cold rebuild records reproducibility and fails on changed members or symbols", { skip: !compiler && "needs cc and nm" }, async t => {
    const f = fixture(t), work = fs.mkdtempSync(path.join(f.temp, "elf-"));
    const object = elfCompiler(work);
    const lock = await f.stored("llvm-sources"), entry = lock.stages["llvm-sources"];
    const cold = async (/** @type {any} */ stored, /** @type {Record<string, string | Buffer>} */ members) => {
      await f.pack("llvm-sources", { NATIVE_JOB_SDK: "cold" }, members, { "llvm-sources": stored });
      return f.packed("llvm-sources");
    };
    const same = await cold(entry, {});
    assert.deepEqual({ ...same, reproducible: entry.reproducible, reason: entry.reason }, entry, "an unchanged key keeps the stored assets");
    assert.equal(same.reproducible, true);
    assert.deepEqual(fs.readdirSync(f.dir), [ "llvm-sources.entry.json" ], "only the verdict is published");
    // A byte-different member with the same symbols: not reproducible yet, with the reason.
    const storeWith = async (/** @type {Record<string, string | Buffer>} */ members) => {
      for (const tag of fs.readdirSync(f.store)) { fs.rmSync(path.join(f.store, tag), { recursive: true }); }
      return (await f.stored("llvm-sources", {}, members)).stages["llvm-sources"];
    };
    const text = await storeWith({ "sdk/stamp.txt": "built at 1\n" });
    const later = await cold(text, { "sdk/stamp.txt": "built at 2\n" });
    assert.equal(later.reproducible, false);
    assert.match(later.reason, /^not reproducible yet: 1 members differ .*sdk\/stamp\.txt/);
    await assert.rejects(cold({ ...text, reproducible: true }, { "sdk/stamp.txt": "built at 2\n" }), /recorded as byte-reproducible, but 1 members differ/);
    await assert.rejects(cold(text, { "sdk/stamp.txt": "built at 1\n", "sdk/new.txt": "" }), /sdk\/new\.txt added/);
    const elf = await storeWith({ "sdk/x.o": object("kept") });
    await assert.rejects(cold(elf, { "sdk/x.o": object("renamed") }), /sdk\/x\.o symbol list changed/);
  });

  stageTest("publish uploads only missing assets and never replaces other bytes", async f => {
    await f.pack("llvm-sources");
    const entry = f.packed("llvm-sources");
    f.publish("llvm-sources");
    assert.deepEqual(f.calls().map(line => line.split(" ").slice(0, 2).join(" ")), [ "api repos/owner/repo/releases/tags/" + entry.release, "release create", "release upload" ]);
    assert.match(f.calls()[1] || "", /--prerelease .*--target 0123456789abcdef0123456789abcdef01234567/);
    const lock = readJson(path.join(f.runner, "sdk.lock.json"));
    assert.deepEqual(lock, { format: "mom-sdk-lock-v1", stages: { "llvm-sources": entry }});
    f.publish("llvm-sources");
    assert.equal(f.calls().filter(line => line.startsWith("release upload")).length, 1, "a published asset is not uploaded again");
    fs.appendFileSync(path.join(f.store, entry.release, entry.assets[0].name), "x");
    assert.throws(() => f.publish("llvm-sources"), /already has .* with other bytes; refusing to replace it/);
    fs.writeFileSync(path.join(f.dir, "llvm-sources.entry.json"), JSON.stringify({ ...entry, key: "0".repeat(64) }));
    assert.throws(() => f.publish("llvm-sources"), /malformed entry/);
    assert.throws(() => sdk.readLock(path.join(f.runner, "llvm-sources.missing")), /ENOENT/);
    fs.writeFileSync(path.join(f.temp, "bad.json"), JSON.stringify({ format: "other", stages: {}}));
    assert.throws(() => sdk.readLock(path.join(f.temp, "bad.json")), /not a mom-sdk-lock-v1 lock file/);
  });

  test("the tar reader refuses malformed headers and paths", async () => {
    const block = (/** @type {string} */ name, /** @type {string} */ type, /** @type {number} */ size, corrupt = false) => {
      const header = Buffer.alloc(512);
      header.write(name, 0); header.write("0000644\0", 100); header.write(size.toString(8).padStart(11, "0") + "\0", 124); header[156] = type.charCodeAt(0);
      header.write("ustar\0", 257); header.write("00", 263); header.fill(32, 148, 156);
      let sum = 0; for (const byte of header) { sum += byte; }
      header.write((corrupt ? sum + 1 : sum).toString(8).padStart(6, "0") + "\0 ", 148);
      return header;
    };
    const read = (/** @type {Buffer[]} */ parts) => sdk.readTar((async function* () { yield Buffer.concat(parts); })(), () => Promise.resolve());
    const end = Buffer.alloc(1024), body = Buffer.alloc(512);
    await read([ block("a", "0", 3), body, end ]);
    await assert.rejects(read([ block("a", "0", 3, true), body, end ]), /checksum differs/);
    await assert.rejects(read([ block("../a", "0", 0), end ]), /not a plain relative file/);
    await assert.rejects(read([ block("/a", "0", 0), end ]), /not a plain relative file/);
    await assert.rejects(read([ block("dev", "3", 0), end ]), /not a plain relative file/);
    await assert.rejects(read([ block("a", "0", 3), body ]), /truncated/);
    await assert.rejects(read([ block("a", "0", 600), body ]), /truncated/);
  });

  stageTest("definedSymbols throws when nm fails to run or exits non-zero", async f => {
    const empty = fs.mkdtempSync(path.join(f.temp, "empty-path-"));
    const bad = Buffer.concat([ Buffer.from("7f454c46", "hex"), Buffer.from("not-an-elf-object") ]);
    f.stageFile("llvm-sources", { "sdk/lib/bad.o": bad });
    if (compiler) {
      await assert.rejects(sdk.scanTar(path.join(f.runner, "native-llvm21-state-ci-sources.tar"), { licence: true }), /nm failed on /);
    }
    const badFile = path.join(f.temp, "bad.o");
    fs.writeFileSync(badFile, bad);
    withEnv({ PATH: empty }, () => assert.throws(() => sdk.definedSymbols(badFile), /nm failed on .*ENOENT/));
  });
});
