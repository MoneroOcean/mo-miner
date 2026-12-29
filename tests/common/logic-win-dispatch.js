"use strict";

const fs = require("node:fs"), path = require("node:path");
const { runInNewContext } = require("node:vm");
const tests = path.dirname(__dirname);

// Even when testing the real resolveNodeRunner, never launch the selected suite.
function dispatch(suite, { sourceCheckout = true, platform = "linux", env = {}, script = "run-hash.js", runner } = {}) {
  const calls = [], routed = [], errors = [], stopped = new Error("fixture process exit");
  let exitCode;
  const minerCommand = {
    repoRoot: "/fixture/source",
    resolveNodeRunner(args, runnerEnv) {
      routed.push({ args: Array.from(args), env: { ...runnerEnv }});
      return { command: "fixture-hardware-runner", args, env: runnerEnv };
    },
    ...runner,
    spawnAndExit(command, args, options) { calls.push({ command, args: Array.from(args), env: { ...options.env }}); },
  };
  const filename = runner ? script : "tests/" + script;
  try {
    runInNewContext(fs.readFileSync(path.join(tests, script), "utf8"), {
      require(name) {
        if (name === "node:fs") { return { existsSync: () => sourceCheckout, readdirSync: () => fs.readdirSync(tests) }; }
        if (name === "node:path") { return path; }
        if (name === "./common/miner-command") { return minerCommand; }
        if (script === "run-perf.js" && name === "./vectors") { return { perfTests: []}; }
        throw new Error(`Unexpected dispatcher dependency: ${name}`);
      },
      process: {
        argv: [ "fixture-node", filename, ...(suite ? [ suite ] : []) ],
        env, platform, execPath: runner ? "fixture-node" : "fixture-local-node",
        exit(code) { exitCode = code; throw stopped; },
      },
      console: { error(message) { errors.push(message); } },
    }, { filename });
  } catch (error) {
    if (error !== stopped) { throw error; }
  }
  return { calls, routed, errors, exitCode };
}

module.exports = { dispatch };
