"use strict";

const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const repo = path.resolve(__dirname, "../..");
const stableFileTime = new Date(1600000000000);

// Producer fixtures publish read-only SDK trees; restore owner write access so cleanup can unlink
// them. Symlinks are skipped so cleanup never changes modes outside the fixture.
function makeWritable(file) {
  if (!fs.existsSync(file)) { return; }
  const stat = fs.lstatSync(file);
  if (stat.isSymbolicLink()) { return; }
  if (stat.isDirectory()) {
    fs.chmodSync(file, 0o700);
    for (const name of fs.readdirSync(file)) { makeWritable(path.join(file, name)); }
  } else if (stat.isFile()) { fs.chmodSync(file, 0o600); }
}

/** Create a private temporary directory removed when test `t` finishes. */
function tempDir(t, prefix, restorePermissions = true, parent = os.tmpdir()) {
  const root = fs.mkdtempSync(path.join(parent, prefix));
  t.after(() => {
    if (restorePermissions) { makeWritable(root); }
    fs.rmSync(root, { recursive: true, force: true });
  });
  return root;
}

/** Plain fixtures may contain external hard links. Unlink them without chmod. */
function plainTempDir(t, prefix, parent) { return tempDir(t, prefix, false, parent); }

/** Pin a file's atime/mtime so a later rewrite can restore them exactly. */
function setStableMtime(file) { fs.utimesSync(file, stableFileTime, stableFileTime); }

/**
 * Change a file's bytes, then restore its content and stable mtime: only ctime reveals the
 * replacement, as with a hostile swap during qualification. The pause outlasts coarse ctime clocks.
 */
function transientRewriteRestore(file) {
  const original = fs.readFileSync(file), before = fs.statSync(file, { bigint: true }), changed = Buffer.from(original);
  changed[0] = (changed[0] || 0) ^ 0xff;
  fs.writeFileSync(file, changed);
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25);
  fs.writeFileSync(file, original);
  setStableMtime(file);
  const after = fs.statSync(file, { bigint: true });
  assert.equal(after.mtimeNs, before.mtimeNs, "restore the original mtime");
  assert.notEqual(after.ctimeNs, before.ctimeNs, "the write must still advance ctime");
  return { mtimeNs: after.mtimeNs, ctimeNs: after.ctimeNs };
}

function sha256(value) { return createHash("sha256").update(value).digest("hex"); }

function fileHashes(files) {
  const { fileHash } = require("../../scripts/build-source-inputs");
  return Object.fromEntries(files.map(file => [ file, fileHash(file) ]));
}

function mkdir(directory, mode) {
  fs.mkdirSync(directory, mode === undefined ? { recursive: true } : { recursive: true, mode });
  return directory;
}

function writeFile(file, data = "fixture\n", modeOrOptions) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  if (typeof modeOrOptions === "number") {
    fs.writeFileSync(file, data);
    fs.chmodSync(file, modeOrOptions);
  } else {
    fs.writeFileSync(file, data, modeOrOptions);
    if (modeOrOptions && typeof modeOrOptions === "object" && modeOrOptions.mode !== undefined) {
      fs.chmodSync(file, modeOrOptions.mode);
    }
  }
  return file;
}

function writeFiles(root, entries, defaultContent = "fixture\n") {
  const written = {};
  const list = Array.isArray(entries)
    ? entries.map(entry => Array.isArray(entry) ? entry : [ entry, defaultContent ])
    : Object.entries(entries);
  for (const [ relative, content, mode ] of list) {
    written[relative] = writeFile(path.join(root, ...relative.split("/")), content, mode);
  }
  return written;
}

function writeJson(file, value, pretty = false) {
  return writeFile(file, JSON.stringify(value, null, pretty ? 2 : undefined) + "\n");
}

function readJson(file) { return JSON.parse(fs.readFileSync(file, "utf8")); }

function rewriteReadOnly(file, data) {
  fs.chmodSync(file, 0o644);
  fs.writeFileSync(file, data);
  fs.chmodSync(file, 0o444);
}

function editJson(file, mutate, pretty = false) {
  const mode = fs.statSync(file).mode & 0o777, readOnly = (mode & 0o200) === 0;
  const parsed = readJson(file), updated = mutate(parsed);
  const next = updated === undefined ? parsed : updated;
  const text = JSON.stringify(next, null, pretty ? 2 : undefined) + "\n";
  if (readOnly) { fs.chmodSync(file, 0o644); }
  fs.writeFileSync(file, text);
  if (readOnly) { fs.chmodSync(file, mode); }
  return next;
}

function writeArchive(file, payload = "") { return writeFile(file, "!<arch>\n" + payload); }

function elfExecutable(size = 128) {
  const data = Buffer.alloc(size);
  data.set([ 0x7f, 0x45, 0x4c, 0x46, 2, 1, 1 ], 0);
  data.writeUInt16LE(3, 16);
  data.writeUInt16LE(62, 18);
  data.writeUInt32LE(1, 20);
  if (size >= 64) {
    data.writeBigUInt64LE(64n, 32);
    data.writeUInt16LE(64, 52);
    data.writeUInt16LE(56, 54);
    data.writeUInt16LE(1, 56);
  }
  return data;
}

function setEnv(entries) {
  for (const [ key, value ] of entries) {
    if (value === undefined) { delete process.env[key]; } else { process.env[key] = value; }
  }
}

// Capture all affected keys before clearing any of them, including keys overridden below.
function restoreEnv(values, clearKeys = []) {
  const keys = new Set([ ...clearKeys, ...Object.keys(values) ]);
  const previous = Array.from(keys, key => [ key, process.env[key] ]);
  return () => setEnv(previous);
}

// Synchronous callers must see thrown errors directly. A promise keeps the override
// in effect through settlement, including rejection.
function withCleanup(run, restore) {
  let result;
  try {
    result = run();
    if (typeof result?.finally === "function") { return result.finally(restore); }
  } catch (error) {
    restore();
    throw error;
  }
  restore();
  return result;
}

function withEnv(values, run) {
  return withCleanup(() => {
    setEnv(Object.entries(values));
    return run();
  }, restoreEnv(values));
}

function mockEnv(t, values, clearKeys = []) {
  t.after(restoreEnv(values, clearKeys));
  for (const key of clearKeys) { delete process.env[key]; }
  setEnv(Object.entries(values));
}

function withSymlinkSwap(target, backup, isDirectory, run) {
  fs.renameSync(target, backup);
  try {
    fs.symlinkSync(backup, target, isDirectory ? "dir" : "file");
    return run();
  } finally {
    fs.unlinkSync(target);
    fs.renameSync(backup, target);
  }
}

function trySymlink(link, target, type) {
  try { fs.symlinkSync(target, link, type); return true; } catch { return false; }
}

function initGitRepo(root, files, { bare, git = "/usr/bin/git" } = {}) {
  mkdir(root);
  const env = { ...process.env, GIT_CONFIG_NOSYSTEM: "1", GIT_CONFIG_GLOBAL: "/dev/null" };
  const runGit = args => {
    const result = spawnSync(git, args, { encoding: "utf8", env, timeout: 10000 });
    assert.equal(result.status, 0, (result.stdout || "") + (result.stderr || ""));
    return (result.stdout || "").trim();
  };
  runGit([ "init", "--quiet", root ]);
  runGit([ "-C", root, "config", "user.name", "fixture" ]);
  runGit([ "-C", root, "config", "user.email", "fixture@example.invalid" ]);
  writeFiles(root, files);
  runGit([ "-C", root, "add", "--all" ]);
  runGit([ "-C", root, "commit", "--quiet", "-m", "fixture" ]);
  const revision = runGit([ "-C", root, "rev-parse", "HEAD" ]);
  if (bare) { runGit([ "clone", "--quiet", "--bare", "--", root, bare ]); }
  return { root, revision, runGit, env };
}

function packTarFixture(archive, baseDir, name, files) {
  const root = mkdir(path.join(baseDir, name));
  writeFiles(root, files);
  mkdir(path.dirname(archive));
  const { packState } = require("../../scripts/native-ci-job");
  const { fileHash } = require("../../scripts/build-source-inputs");
  packState(archive, baseDir, [ name ]);
  return { root, archive, sha256: fileHash(archive) };
}

function runNode(script, args = [], options = {}) {
  const scriptPath = path.isAbsolute(script) ? script : path.resolve(repo, script);
  return spawnSync(process.execPath, [ scriptPath, ...args ], {
    cwd: repo, encoding: "utf8", timeout: 30000, windowsHide: true, ...options,
  });
}

function assertImportExcludes(moduleFile, forbidden, extraSource = "") {
  const resolved = path.isAbsolute(moduleFile) ? moduleFile : path.resolve(repo, moduleFile);
  const script = `
    const Module = require("node:module"), path = require("node:path"), orig = Module._load;
    const blocked = new Set(${JSON.stringify(forbidden)});
    Module._load = function(req, ...rest) {
      const base = path.basename(String(req)).replace(/\\.js$/, "");
      if (blocked.has(req) || blocked.has(base)) { throw new Error("blocked import: " + req); }
      return orig.call(this, req, ...rest);
    };
    require(${JSON.stringify(resolved)});
    ${extraSource}
  `;
  const result = spawnSync(process.execPath, [ "--max-old-space-size=128", "-e", script ], {
    cwd: repo, encoding: "utf8", timeout: 30000, maxBuffer: 64 << 10, windowsHide: true,
  });
  assert.equal(result.error, undefined);
  assert.equal(result.signal, null);
  assert.equal(result.status, 0, result.stderr || result.stdout);
  return result;
}

// Keep the original assertion detail and identify the failing row in a series.
function assertRows(rows, check) {
  let index = 0;
  for (const row of rows) {
    ++index;
    try { check(row); } catch (error) {
      if (error instanceof assert.AssertionError) { error.message = "Case " + index + ": " + error.message; }
      throw error;
    }
  }
}

// Prepare one row at a time, before entering assert.throws. A setup error must
// never be mistaken for the expected failure of the operation under test.
function assertThrowsEach(fn, cases, defaultPattern, prepare) {
  assertRows(cases, entry => {
    const [ value, pattern ] = defaultPattern === undefined ? entry : [ entry, defaultPattern ];
    const input = prepare ? prepare(value) : value;
    assert.throws(() => fn(input), pattern);
  });
}

async function assertRejectsEach(fn, cases, defaultPattern) {
  for (const entry of cases) {
    const [ value, pattern ] = defaultPattern === undefined ? entry : [ entry, defaultPattern ];
    await assert.rejects(() => Promise.resolve(fn(value)), pattern);
  }
}

function assertAbsent(files) {
  for (const file of files) { assert.equal(fs.existsSync(file), false, file); }
}

function assertTamperedFiles(targets, check, defaultPattern, mutate = file => fs.appendFileSync(file, "\ntampered\n")) {
  for (const row of targets) {
    const [ file, pattern = defaultPattern, alter = mutate ] = Array.isArray(row) ? row : [ row ];
    const mode = fs.statSync(file).mode & 0o777, saved = fs.readFileSync(file);
    if ((mode & 0o200) === 0) { fs.chmodSync(file, 0o644); }
    try {
      alter(file, saved);
      assert.throws(check, pattern);
    } finally {
      if (fs.existsSync(file)) { fs.chmodSync(file, 0o644); }
      fs.writeFileSync(file, saved);
      fs.chmodSync(file, mode);
    }
  }
}

function assertUnlinkedFiles(targets, check, defaultPattern) {
  assertTamperedFiles(targets, check, defaultPattern, file => fs.unlinkSync(file));
}

/** Structural PE fixture, not a compiled executable or an execution claim. */
function nativePeFixture() {
  const bytes = Buffer.alloc(16384), header = bytes.subarray(0, 4096), pe = 128, optional = pe + 24, table = optional + 240;
  header.writeUInt16LE(0x5a4d); header.writeUInt32LE(pe, 0x3c); header.writeUInt32LE(0x4550, pe);
  header.writeUInt16LE(0x8664, pe + 4); header.writeUInt16LE(3, pe + 6); header.writeUInt16LE(240, pe + 20);
  header.writeUInt16LE(0x20b, optional); header.writeUInt32LE(4096, optional + 32); header.writeUInt32LE(512, optional + 36);
  header.writeUInt32LE(16384, optional + 56); header.writeUInt32LE(4096, optional + 60); header.writeUInt16LE(0x160, optional + 70);
  for (const [ i, name, flags ] of [[ 0, ".text", 0x60000020 ], [ 1, ".data", 0xc0000040 ], [ 2, ".mompp", 0x40000040 ]]) {
    const at = table + i * 40; header.write(name, at); header.writeUInt32LE(4096, at + 8); header.writeUInt32LE((i + 1) * 4096, at + 12);
    header.writeUInt32LE(4096, at + 16); header.writeUInt32LE((i + 1) * 4096, at + 20); header.writeUInt32LE(flags, at + 36);
  }
  bytes.writeUInt32LE(0x504d4f4d, 12288); bytes.writeUInt32LE(0x34393050, 12292); bytes.writeUInt32LE(1, 12296);
  return { bytes, header, pe, optional, table };
}

// Race the first open of the selected path only, restoring the original before the
// callback so later reads, writes and the test's cleanup use the real filesystem.
function mockFileOpen(t, file, race) {
  const open = fs.openSync;
  const mock = t.mock.method(fs, "openSync", (...args) => {
    const original = () => Reflect.apply(open, fs, args);
    if (args[0] !== file) { return original(); }
    mock.mock.restore();
    return race(original);
  });
}

// Install the fault after creating the file so close counts cover only the reader.
function checkReadFailure(t, read, inspect, error) {
  const close = t.mock.method(fs, "closeSync");
  t.mock.method(fs, "readSync", read);
  if (error) { assert.throws(inspect, error); } else { assert.equal(inspect(), false); }
  assert.equal(close.mock.callCount(), 1);
}

function crc32(data) {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit++) { crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0); }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Build a tiny stored (uncompressed) ZIP with ordinary Unix 0644 file modes. Names are written
 * verbatim, so tests can include duplicate, traversal or otherwise malformed member paths.
 */
function storedZip(entries) {
  const local = [], central = []; let offset = 0;
  for (const [ name, value ] of entries) {
    const nameBytes = Buffer.from(name), data = Buffer.from(value), crc = crc32(data), header = Buffer.alloc(30);
    header.writeUInt32LE(0x04034b50, 0); header.writeUInt16LE(20, 4); header.writeUInt32LE(crc, 14);
    header.writeUInt32LE(data.length, 18); header.writeUInt32LE(data.length, 22); header.writeUInt16LE(nameBytes.length, 26);
    local.push(header, nameBytes, data);
    const row = Buffer.alloc(46); row.writeUInt32LE(0x02014b50, 0); row.writeUInt16LE(0x0314, 4); row.writeUInt16LE(20, 6);
    row.writeUInt32LE(crc, 16); row.writeUInt32LE(data.length, 20); row.writeUInt32LE(data.length, 24);
    row.writeUInt16LE(nameBytes.length, 28); row.writeUInt32LE((0o100644 << 16) >>> 0, 38); row.writeUInt32LE(offset, 42);
    central.push(row, nameBytes); offset += header.length + nameBytes.length + data.length;
  }
  const centralBytes = Buffer.concat(central), end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(entries.length, 8); end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(centralBytes.length, 12); end.writeUInt32LE(offset, 16);
  return Buffer.concat([ ...local, centralBytes, end ]);
}

module.exports = {
  repo, plainTempDir, tempDir, setStableMtime, transientRewriteRestore, sha256, fileHashes, mkdir, writeFile, writeFiles,
  writeJson, readJson, rewriteReadOnly, editJson, writeArchive, elfExecutable, nativePeFixture, mockFileOpen, checkReadFailure,
  storedZip, withCleanup, withEnv, mockEnv, withSymlinkSwap, trySymlink, initGitRepo, packTarFixture, runNode,
  assertAbsent, assertRows, assertImportExcludes, assertThrowsEach, assertRejectsEach,
  assertTamperedFiles, assertUnlinkedFiles,
};
