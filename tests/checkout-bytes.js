"use strict";

const {
  test, assert, fs, path, spawnSync, assertRows, plainDirectoryTest,
} = require("./common/host-test");

test.describe("Source checkout bytes", () => {
  const repo = path.resolve(__dirname, "..");

  function run(command, args, options = {}) {
    const result = spawnSync(command, args, { encoding: "utf8", timeout: 30000, ...options });
    assert.equal(result.error, undefined, result.error?.message);
    return result;
  }

  plainDirectoryTest("source checkout preserves authenticated text and binary bytes with Windows autocrlf", "mom-checkout-bytes-", (fixture) => {
    const files = new Map([
      [ "helper.sh", Buffer.from("#!/bin/sh\nprintf 'fixture\\n'\n") ],
      [ "worker.cpp", Buffer.from("int main() { return 0; }\n") ],
      [ "installer.ps1", Buffer.from("Write-Output 'fixture'\n") ],
      [ "binary.dat", Buffer.from([ 0, 10, 13, 10, 255 ]) ],
    ]);
    const git = args => {
      const result = run("git", [ "-c", "core.autocrlf=true", ...args ], { cwd: fixture });
      assert.equal(result.status, 0, result.stderr);
    };
    fs.copyFileSync(path.join(repo, ".gitattributes"), path.join(fixture, ".gitattributes"));
    git([ "init", "--quiet" ]);
    for (const [ name, bytes ] of files) { fs.writeFileSync(path.join(fixture, name), bytes); }
    git([ "add", "--", ".gitattributes", ...files.keys() ]);
    for (const name of files.keys()) { fs.unlinkSync(path.join(fixture, name)); }
    git([ "checkout-index", "--all" ]);
    assertRows(files, ([ name, bytes ]) =>
      assert.ok(fs.readFileSync(path.join(fixture, name)).equals(bytes), `${name}: checkout changed bytes`));
  });
});
