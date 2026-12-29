"use strict";

const {
  test, assert, path, assertFields, assertProperties, assertRows, plainDirectoryTest, runNode,
  writeFile, writeJson,
} = require("./common/host-test");
const { normalizeBuildEnvironment, releaseBuildEnvironment } = require("../scripts/build-environment");

const { npmEnvironment } = require("./common/rest-build-env");

const key = process.platform === "win32" ? "Path" : "PATH";
const callerPath = process.platform === "win32" ? "C:\\caller\\bin;C:\\Windows" : "/caller/bin:/usr/bin";

test.describe("Build environment normalization", () => {
  // The release, Windows GPU and SDK builds all take their environment from releaseBuildEnvironment().
  test("release builds select every policy worker, drop the npm scaffold and refuse inherited worker controls", () => {
    const original = { ...npmEnvironment(callerPath, process.platform), MOM_GPU_BACKEND: "intel",
      MOM_LINUX_BUILD_COMPILER: "oneapi", MOM_REUSE_BUILT_WORKER: "1", MOM_BUILD_JOBS: "2", MOM_FORCE_REBUILD: "1",
      MOM_LINUX_BUILD_PLAN_ONLY: "0", MOM_DPCPP_IMPL: "", MOM_COMBINED_TARGETS: "" };
    const before = { ...original }, env = releaseBuildEnvironment(original);
    assert.deepEqual(original, before, "the caller's environment stays untouched");
    assertFields(env, { [key]: callerPath, npm_package_json: undefined, MOM_GPU_BACKEND: "all", MOM_LINUX_BUILD_COMPILER: "all",
      MOM_PORTABLE_BUILD: "1", MOM_REUSE_BUILT_WORKER: "0", MOM_BUILD_JOBS: "2", MOM_FORCE_REBUILD: "1" });
    assertRows([[ "MOM_CPU_MARCH", "native", /Unset MOM_CPU_MARCH/ ],
      [ "MOM_FORCE_REBUILD", "yes", /MOM_FORCE_REBUILD must be 0 or 1/ ], [ "MOM_LINUX_BUILD_PLAN_ONLY", "1", /Unset MOM_LINUX_BUILD_PLAN_ONLY/ ],
      [ "MOM_DPCPP_IMPL", "dpcpp-opencl", /Unset MOM_DPCPP_IMPL/ ], [ "MOM_COMBINED_TARGETS", "spir64", /Unset MOM_COMBINED_TARGETS/ ]], ([ name, value, message ]) =>
      assert.throws(() => releaseBuildEnvironment({ ...before, [name]: value }), message, name));
  });

  plainDirectoryTest("actual npm CLI resolves shared distro run-script metadata without executing it", "mom-npm-layout-", (temp) => {
    const cli = path.join(temp, "node_modules/npm/bin/npm-cli.js");
    const runScript = path.join(temp, "node_modules/@npmcli/run-script");
    writeFile(cli, "throw new Error('npm CLI must not execute');\n");
    writeJson(path.join(runScript, "package.json"), { name: "@npmcli/run-script", main: "index.js" });
    writeFile(path.join(runScript, "index.js"), "throw new Error('run-script must not execute');\n");
    const env = npmEnvironment(callerPath, process.platform), oldCli = env.npm_execpath;
    assert.ok(oldCli && env[key]);
    env.npm_execpath = cli;
    env[key] = env[key].replace(path.resolve(path.dirname(oldCli), "../node_modules/@npmcli/run-script/lib/node-gyp-bin"),
      path.join(runScript, "lib/node-gyp-bin"));
    const normalized = normalizeBuildEnvironment(env);
    assertFields(normalized, { [key]: callerPath, npm_package_json: undefined });
    // Existing caller scaffolds cannot be removed merely because metadata resolves.
    const shadowed = { ...env, [key]: "caller-tools" + path.delimiter + env[key] };
    assert.deepEqual(normalizeBuildEnvironment(shadowed), shadowed);
  });

  test("npm build environment removes one exact scaffold and only consumes its anchor", () => {
    const original = "/source/project/node_modules/.bin:/custom tools/bin:/usr/bin:";
    const env = npmEnvironment(original);
    const result = normalizeBuildEnvironment(env, "linux");
    assertFields(result, { PATH: original, npm_package_json: undefined, npm_config_jobs: "4", npm_lifecycle_event: "build:release" });
    assert.ok(env["npm_package_json"]);
    assert.deepEqual(normalizeBuildEnvironment(result, "linux"), result);
  });

  test("direct, malformed and shadowed npm paths preserve the complete environment", () => {
    const good = npmEnvironment("/usr/bin");
    assert.ok(good["PATH"]);
    assertRows([{ PATH: "/usr/bin" }, { ...good, npm_package_json: "package.json" },
      { ...good, npm_execpath: "/tools/custom.js" }, { ...good, npm_lifecycle_event: "" },
      { ...good, PATH: "/deliberate/shadow/bin:" + good["PATH"] },
      { ...good, PATH: good["PATH"].replace("/source/node_modules/.bin:", "") },
      { ...good, PATH: good["PATH"] + "\n" }], (env) => assert.deepEqual(normalizeBuildEnvironment(env, "linux"), env));
  });

  test("ambiguous repeated scaffold stays intact; nested normalized boundaries consume fresh anchors", () => {
    const original = "/caller/bin:/usr/bin";
    const outer = npmEnvironment(original);
    assert.ok(outer["PATH"]);
    const ambiguous = npmEnvironment(outer["PATH"]);
    assert.deepEqual(normalizeBuildEnvironment(ambiguous, "linux"), ambiguous);
    const outerChild = normalizeBuildEnvironment(outer, "linux");
    assert.ok(outerChild["PATH"]);
    const inner = npmEnvironment(outerChild["PATH"]);
    assert.equal(normalizeBuildEnvironment(inner, "linux")["PATH"], original);
    // Deliberate identical scaffold in the caller remains protected after consumption.
    const callerScaffold = npmEnvironment(original)["PATH"];
    const child = { ...outerChild, PATH: callerScaffold };
    assert.deepEqual(normalizeBuildEnvironment(child, "linux"), child);
  });

  test("Windows PATH casing, caller shadow entries and Unicode are retained exactly", () => {
    const original = "C:\\source\\project\\node_modules\\.bin;C:\\工具\\bin;C:\\Windows;";
    const env = npmEnvironment(original, "win32");
    const result = normalizeBuildEnvironment({ ...env, PATH: env["Path"] }, "win32");
    assertFields(result, { Path: original, PATH: original, npm_package_json: undefined });
    const inconsistent = { ...env, PATH: "C:\\shadow" };
    assert.deepEqual(normalizeBuildEnvironment(inconsistent, "win32"), inconsistent);
  });

  test("build environment CLI has unambiguous consumed, unchanged and ASCII JSON results", () => {
    const run = (arg, env) => runNode("scripts/build-environment.js", [ arg ], { env, timeout: 5000 });
    const fixture = npmEnvironment("/工具/bin:/usr/bin", process.platform);
    const env = { ...process.env };
    // npm merges case-insensitive PATH keys; this fixture supplies one fresh key.
    for (const key of Object.keys(env)) {
      if (/^path$/i.test(key)) { delete env[key]; }
    }
    Object.assign(env, fixture);
    const plain = run("--path", env);
    assert.equal(plain.status, 0);
    const expected = normalizeBuildEnvironment(env);
    const pathKey = Object.keys(expected).find(name => process.platform === "win32" ? /^path$/i.test(name) : name === "PATH");
    assert.ok(pathKey);
    assert.equal(plain.stdout, expected[pathKey]);
    const json = run("--json", env);
    assert.equal(json.status, 0);
    assert.equal([ ...json.stdout ].some(char => char.charCodeAt(0) > 127), false);
    assert.equal(JSON.parse(json.stdout), plain.stdout);
    const unchanged = run("--path", expected);
    assertProperties(unchanged, { status: 3, stdout: "" });
  });
});
