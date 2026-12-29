"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { expectRun } = require("./cpp-source");
const { tempDir, repo, mkdir, writeFile } = require("./fs-fixture");
const { psQuote, runPowerShellOk } = require("./local-native-windows");

const windows = process.platform === "win32";
const scriptPath = (...parts) => path.join(repo, "scripts", ...parts);
const readScript = name => fs.readFileSync(scriptPath(name), "utf8");
const buildHelper = scriptPath("windows-incremental-build.ps1");
const buildWorkers = [ "build-sycl-cuda-win.ps1", "build-sycl-adaptivecpp-win.ps1" ];
const makeDriver = (root, source) => writeFile(path.join(root, "driver.ps1"), source);

// Copy the real build support files alongside the test's selected mocks.
function copyBuildScripts(root, extra = []) {
  const scripts = mkdir(path.join(root, "scripts"));
  const support = [ "windows-msbuild-cache.ps1", "windows-incremental-build.ps1", "build-environment.js" ];
  for (const name of [ ...support, ...extra ]) {
    fs.copyFileSync(scriptPath(name), path.join(scripts, name));
  }
  return scripts;
}

// Compare first occurrences after the script prologue. A missing guard has index -1 and must fail.
function assertBefore(source, guard, ...actions) {
  const at = source.indexOf(guard);
  assert(at > 0, `Expected ${guard} after the prologue`);
  for (const action of actions) { assert(at < source.indexOf(action), `Expected ${guard} before ${action}`); }
  return at;
}

function assertFiles(root, files, label = root) {
  for (const [ file, content ] of Object.entries(files)) {
    assert.equal(fs.readFileSync(path.join(root, file), "utf8"), content, `${label}: missing or changed ${file}`);
  }
}

function assertNoStaging(root) {
  for (const name of [ "build-platforms-hold", "build-windows-completed" ]) {
    assert(!fs.existsSync(path.join(root, name)), name);
  }
}

// Canonicalize only the new private root, leaving deliberate junction/escape paths untouched.
function windowsTest(name, run) {
  test(name, { skip: !windows }, t => run(fs.realpathSync.native(tempDir(t, "mom-win-script-")), t));
}

function psCommand(command, options = {}, shell = "powershell.exe") {
  return expectRun(shell, [ "-NoProfile", "-NonInteractive", "-Command", command ], {
    windowsHide: true, timeout: 30000, ...options,
  }).stdout;
}

// Use the native shell's Set-Content defaults for both initial files and later edits.
const fixtureCommands = String.raw`
function Assert-Fixture($Condition, [string]$Name) { if (-not $Condition) { throw $Name } }
function Assert-Rejected([scriptblock]$Action, [string]$Message) {
  try { & $Action } catch { return }
  throw $Message
}
function New-FixtureFile($Root, $Name, $Content) {
  $file = Join-Path $Root $Name
  Set-Content -LiteralPath $file $Content
  return $file
}
`;

// Run in a fresh process. A marker distinguishes full execution from an accidental early exit.
function runBuild(root, body, marker, { strict, cwd, setup = `. ${psQuote(buildHelper)}` } = {}) {
  const script = [
    "$ErrorActionPreference = 'Stop'",
    ...(strict ? [ "Set-StrictMode -Version Latest" ] : []),
    setup,
    fixtureCommands,
    `$fixture = ${psQuote(root)}`,
    body,
    `Write-Output '${marker}'`,
  ].join("\n");
  const output = runPowerShellOk(makeDriver(root, script), [], { cwd });
  assert(output.includes(marker), output);
}

module.exports = {
  windows, scriptPath, readScript, buildHelper, buildWorkers, makeDriver,
  copyBuildScripts, assertBefore, assertFiles, assertNoStaging, windowsTest, psCommand, runBuild,
};
