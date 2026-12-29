"use strict";

const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const test = require("node:test");
const path = require("node:path");
const { assertThrowsEach, repo, runNode } = require("./fs-fixture");
const { assertFields, assertMatches } = require("./logic-win-contracts");
const { cppWarnings, expectRun, writeCppProbe } = require("./cpp-source");

const cxx = process.env["CXX"] || "c++";
const read = file => fs.readFileSync(path.join(repo, file), "utf8");
const native = (file = "") => path.join(__dirname, "../native", file);

// The only include paths for these probes are the ones selected by the caller.
function buildCpp(executable, args, {
  flags = [ "-std=c++17", "-O2", ...cppWarnings ], timeout = 30000, compiler = cxx, ...options
} = {}) {
  expectRun(compiler, [ ...flags, ...args, "-o", executable ], { timeout, ...options });
  return executable;
}

function runFixture(directory, name, lines, { flags = [], libraries = [], args = [], compile, timeout = 30000, ...run } = {}) {
  const { source, executable } = writeCppProbe(directory, name, lines, { flag: "wx" });
  buildCpp(executable, [ ...flags, source, ...libraries ], compile);
  return expectRun(executable, args, { timeout, ...run });
}

// Register both hooks on the suite so skipped suites allocate nothing and failed builds still clean up.
function suiteFixture(prefix, prepare) {
  const files = { directory: "", executable: "" };
  test.before(() => {
    files.directory = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
    if (prepare !== undefined) { files.executable = prepare(files.directory); }
  });
  test.after(() => { if (files.directory) { fs.rmSync(files.directory, { recursive: true, force: true }); } });
  return files;
}

function suiteBinary(prefix, args, options) {
  return suiteFixture(prefix, dir => buildCpp(path.join(dir, "fixture"), args, options));
}

// Reconstruct a changed source file or one named hunk, dropping patch headers and the opposite side.
function patchSource(patch, file, { side = "+", marker, context = true } = {}) {
  const header = "diff --git a/" + file + " b/" + file;
  const section = patch.split(/(?=^diff --git )/m).find(part => part.split(/\r?\n/, 1)[0] === header);
  assert.ok(section, "Missing original source patch: " + file);
  const hunks = section.split(/^@@ /m).slice(1);
  const selected = marker ? hunks.filter(hunk => hunk.split("\n", 1)[0].includes(marker)) : hunks;
  assert.ok(selected.length && (!marker || selected.length === 1), "Missing or ambiguous hunk: " + (marker || file));
  return selected.flatMap(hunk => hunk.split(/\r?\n/).slice(1))
    .filter(line => line.startsWith(side) || (context && line.startsWith(" ")))
    .map(line => line.slice(1)).join("\n");
}

function acppHarness(t) {
  const probe = spawnSync(cxx, [ "--version" ], { encoding: "utf8", timeout: process.platform === "win32" ? 30000 : 5000 });
  if (probe.error?.code === "ENOENT") { t.skip("a host C++17 compiler is required"); return false; }
  assert.equal(probe.status, 0, probe.error?.message || probe.stderr);
  return true;
}

function runAcpp(root, name, code, flags, timeout, args, options) {
  const compile = { flags: [ "-std=c++17", "-O0", "-g0" ], timeout: process.platform === "win32" ? 60000 : timeout, maxBuffer: 1 << 20 };
  return runFixture(root, name, code, { flags, args, compile, maxBuffer: 1 << 20, ...options });
}

// Register each row separately so hooks, cleanup and failures stay local to the named case.
function testCases(rows, run) {
  for (const [ name, ...args ] of rows) {
    test(name, t => run(t, ...args));
  }
}

// Construct each fixture inside the named test so its mocks and cleanup remain local.
function fixtureTests(options, create) {
  return (name, run) => test(name, options, t => run(create(t), t));
}

// Keep bad input construction outside the assertion. Only the operation under test may reject.
function rejectCases(check, pattern, rows) {
  testCases(rows, (_t, ...inputs) => assertThrowsEach(check, inputs, pattern));
}

function sourceTests(source, rows) {
  testCases(rows, (_t, required, forbidden = []) => {
    assertMatches(source, [].concat(required));
    for (const pattern of [].concat(forbidden)) { assert.doesNotMatch(source, pattern); }
  });
}

// A rejected invocation must fail at admission, before touching tools or creating output.
function checkBuildGate(script, args = [], env = { MOM_AOT_BUILD_ONLY: "0" },
  expected = /MOM_AOT_BUILD_ONLY=1/, forbidden = /ENOENT|spawn/) {
  const result = runNode("scripts/" + script, args, { timeout: 5000, env: { ...process.env, PATH: "/unavailable", ...env }});
  assert.equal(result.status, 1, result.error?.message || result.stderr);
  assert.match(result.stderr, expected);
  assert.doesNotMatch(result.stderr, forbidden);
}

// Resolve paths lazily. The shared directory exists only while the suite runs.
function hostSuite(name, prefix, define) {
  test.describe(name, { skip: process.platform !== "linux" }, () => {
    const files = suiteFixture(prefix);
    define((...parts) => {
      assert.ok(files.directory, `${name}: fixture directory requested before suite setup`);
      return path.join(files.directory, ...parts);
    });
  });
}

// These probes use their own generated headers as the only explicit include directory.
function compilePrivateFixture(directory, source, name, flags, compiler = process.env["CXX"] || "c++") {
  return buildCpp(path.join(directory, name), [ "-I", directory, native(source) ], {
    compiler, flags: [ "-std=c++17", "-O2", ...flags ],
  });
}

module.exports = {
  acppHarness, assertFields, buildCpp, checkBuildGate, compilePrivateFixture, cxx, fixtureTests,
  hostSuite, native, patchSource, read, rejectCases, runAcpp, runFixture, sourceTests, suiteBinary, suiteFixture, testCases,
};
