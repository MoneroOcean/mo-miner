"use strict";

const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const { plainTempDir } = require("./temp-dir");
const { admitWorkspace } = require("../../scripts/build-local-native-sdk");

/** @template T @param {import("node:test").TestContext} t @param {(workspace:string)=>T} context */
function localFixture(t, context) {
  const root = plainTempDir(t, "mom-local-sdk-"), workspace = path.join(root, "native-sdk");
  admitWorkspace(workspace, fs.realpathSync(path.resolve(__dirname, "../..")));
  return { root, workspace, context: context(workspace) };
}

/** @param {string} root */
function compilerTools(root) {
  const bin = path.join(root, "tools"); fs.mkdirSync(bin);
  /** @param {string} name */
  const tool = name => {
    const file = path.join(bin, name);
    fs.writeFileSync(file, "fixture\n", { flag: "wx", mode: 0o755 });
    return file;
  };
  return { git: tool("git"), cmake: tool("cmake"), ninja: tool("ninja"), cc: tool("icx"), cxx: tool("icpx") };
}

/** Assert both ways of launching a local SDK slice. For an enclosing scope, supply just
 * the kernel files so the real scope validator and the child launcher both run.
 * @param {import("node:test").TestContext} t @param {boolean} enclosed @param {string} systemdRun
 * @param {string} label @param {string} script @param {string[]} args */
function scopedLaunch(t, enclosed, systemdRun, label, script, args) {
  const environment = { ...process.env, MOM_BUILD_JOBS: "2", MOM_LOCAL_NATIVE_SCOPE: enclosed ? "1" : "" },
    file = path.resolve(__dirname, "../../scripts", script), calls = /** @type {string[]} */ ([]);
  if (enclosed) {
    const read = fs.readFileSync;
    t.mock.method(fs, "readFileSync", (/** @type {unknown} */ name, /** @type {unknown[]} */ ...options) => {
      switch (name) {
        case "/proc/self/cgroup": return "0::/test.scope\n";
        case "/proc/self/mountinfo": return "31 22 0:30 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
        case "/sys/fs/cgroup/test.scope/memory.max": calls.push("memory"); return String(4 * 1024 ** 3);
        case "/sys/fs/cgroup/test.scope/memory.swap.max": calls.push("swap"); return "0";
        default: return Reflect.apply(read, fs, [ name, ...options ]);
      }
    });
  }
  /** @type {typeof import("../../scripts/build-local-native-sdk").runCommand} */
  const run = (command, argv, options) => {
    assert.equal(options.env["MOM_AOT_BUILD_ONLY"], "1");
    assert.equal(options.env["MOM_BUILD_JOBS"], "2");
    assert.ok(!Object.hasOwn(options, "timeout"));
    const child = options.label === label ? [ file, ...args ] : [ file, "--memory-probe" ];
    if (enclosed) {
      assert.equal(options.env["MOM_LOCAL_NATIVE_SCOPE"], "1");
      assert.equal(command, process.execPath);
      assert.deepEqual(argv, child);
    } else {
      assert.equal(command, systemdRun);
      assert.deepEqual(argv, [ "--user", "--scope", "--quiet", "--property=MemoryMax=" + 4 * 1024 ** 3,
        "--property=MemorySwapMax=0", "--", process.execPath, ...child ]);
    }
    calls.push(options.label);
    return { pid: 1, output: [], stdout: Buffer.alloc(0), stderr: Buffer.alloc(0), status: 0, signal: null };
  };
  const proof = enclosed ? [ "memory", "swap" ] : [];
  return { run, environment, verify: () => assert.deepEqual(calls, [ ...proof, "systemd memory-limit preflight",
    ...proof, label ]) };
}

module.exports = { compilerTools, localFixture, scopedLaunch };
