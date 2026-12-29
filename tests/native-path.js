"use strict";

const { test, assert, fs, path, assertRows, directoryTest, plainTempDir, testRows } = require("./common/host-test");
const esbuild = require("esbuild");
const nativeAliases = require("../scripts/native-bundle");
const shim = require("../runtime/path-internals");

test.describe("Native path source compatibility", () => {
  const output = plainTempDir(test, "mom-native-path-");
  const aliases = nativeAliases(output);
  let compiled;
  test.before(() => {
    const bundled = path.join(output, "path.cjs");
    esbuild.buildSync({ entryPoints: [ aliases["node:path"] ], outfile: bundled, bundle: true,
      platform: "neutral", format: "cjs", alias: aliases });
    compiled = require(bundled);
  });
  test("generated source retains its MIT license and exact build-Node provenance", () => {
    assert.match(fs.readFileSync(aliases["node:path"], "utf8"), /Copyright Joyent/);
    const provenance = JSON.parse(fs.readFileSync(path.join(output, "node-path-source.json"), "utf8"));
    assert.equal(provenance.node, process.version); assert.match(provenance.sha256, /^[a-f0-9]{64}$/);
  });
  testRows("POSIX normalization handles parent segments and trailing separators", [ "", "./", "a/..", "a/../", "///", "/a/../../b" ],
    (value) => assert.equal(compiled.posix.normalize(value), path.posix.normalize(value)));
  testRows("Windows normalization retains drive, UNC and namespace rules",
    [ "C:", "C:\\", "C:relative", "\\\\host\\share\\a\\..", "\\\\?\\C:\\a" ],
    (value) => assert.equal(compiled.win32.normalize(value), path.win32.normalize(value)));
  testRows("resolve and relative use actual current-directory semantics", [ "posix", "win32" ], (api) => {
    const kind = api;
    assert.equal(compiled[kind].resolve("a", "..", "é"), path[kind].resolve("a", "..", "é"));
    assert.equal(compiled[kind].relative("a", "b"), path[kind].relative("a", "b"));
  });
  testRows("format, parse, basename and extensions match the maintained Node implementation", [ "posix", "win32" ], (kind) => {
    for (const value of [ "é/💎.txt", "C:\\dir\\file.ext", ".env", "a." ]) {
      assert.deepEqual(compiled[kind].parse(value), path[kind].parse(value));
      assert.equal(compiled[kind].basename(value, ".ext"), path[kind].basename(value, ".ext"));
      assert.equal(compiled[kind].format({ name: "file", ext: "txt" }),
        path[kind].format({ name: "file", ext: "txt" }));
    }
  });
  test("invalid string arguments retain TypeError and stable error code", () => {
    assert.throws(() => compiled.join(4),
      { name: "TypeError", code: "ERR_INVALID_ARG_TYPE" });
  });
  test("invalid format objects cannot be coerced into paths", () => {
    const target = compiled;
    assertRows([ null, [], 1 ], (value) => assert.throws(() => target.format(value),
      { code: "ERR_INVALID_ARG_TYPE" }));
  });
  test("unimplemented glob semantics fail explicitly rather than returning a guessed match", () => {
    if ("matchesGlob" in compiled) { assert.throws(() => compiled.matchesGlob("a", "*"), /not implemented/); }
  });
  test("internal lazy modules initialize exactly once", () => {
    let calls = 0; const lazy = shim.getLazy(() => ++calls); assert.equal(lazy(), 1); assert.equal(lazy(), 1);
  });
  test("bound builtin methods do not depend on a method receiver", () => {
    assert.equal(shim.primordials.ArrayPrototypeJoin([ "a", "b" ], "/"), "a/b");
    assert.equal(shim.primordials.StringPrototypeSlice("abcd", 1, 3), "bc");
  });
  directoryTest("Node 24's reviewed lazy-glob import binds without adding filesystem glob behavior", "mom-native-path24-", (root, t) => {
    const internals = process, original = internals.binding;
    const source = "const {getLazy}=require('internal/util'); const glob=getLazy(()=>require('internal/fs/glob').matchGlobPattern); module.exports={matchesGlob:(s,p)=>glob()(s,p)};";
    t.mock.method(internals, "binding", (name) => name === "natives" ? { path: source } : original(name));
    const selected = nativeAliases(root), bundled = path.join(root, "path.cjs");
    assert.equal(Reflect.get(selected, "internal/fs/glob"), Reflect.get(selected, "internal/util"));
    esbuild.buildSync({ entryPoints: [ selected["node:path"] ], outfile: bundled, bundle: true, platform: "neutral", format: "cjs", alias: selected });
    assert.throws(() => require(bundled).matchesGlob("a", "*"), /not implemented/);
  });
  directoryTest("reviewed lazy aliases do not permit arbitrary Node internals", "mom-native-path-unreviewed-", (root, t) => {
    const internals = process, original = internals.binding;
    t.mock.method(internals, "binding", (name) => name === "natives" ? { path: "require('internal/fs/unreviewed')" } : original(name));
    assert.throws(() => nativeAliases(root), /unreviewed internal dependency/); assert.deepEqual(fs.readdirSync(root), []);
  });
});
