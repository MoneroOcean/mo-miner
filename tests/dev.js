"use strict";

const {
  test, assert, fs, path, spawnSync, assertFields, assertRows, plainTempDir, testRows,
} = require("./common/host-test");
const { npmEnvironment } = require("./common/rest-build-env");
const { runDev, windowsDevCommand, nativeDevEnvironment, windowsRuntimeEnvironment } = require("../scripts/dev");

const repo = path.resolve(__dirname, ".."), containerScript = path.join(repo, "scripts/dev-container.sh"),
  hostScript = path.join(repo, "scripts/multicompiler-entrypoint.sh");

// Record each launch as seen by the child, including the Windows build before the runtime command.
function dispatch(platform, env, args, statuses = platform === "win32" ? [ 0, 0 ] : [ 0 ]) {
  const calls = [];
  const result = runDev(platform, "x64", env, args, (command, forwarded, options) => {
    assertFields(options, { cwd: repo, stdio: "inherit", shell: undefined });
    assert.ok(options.env);
    if (forwarded[0] === containerScript) { assert.equal(options.env, env); }
    assert.ok(calls.length < statuses.length, `unexpected launch of ${command}`);
    const status = statuses[calls.length];
    calls.push({ command, args: forwarded.slice(), env: { ...options.env },
      windowsVerbatimArguments: options.windowsVerbatimArguments });
    return { status };
  });
  assert.equal(calls.length, statuses.length);
  assert.equal(result, statuses.at(-1) ?? 1);
  return calls;
}

function linuxDev(env, args, expected = args, script = containerScript, status = 0) {
  const forwarded = [ script, ...expected ], [ launch ] = dispatch("linux", env, args, [ status ]);
  assertFields(launch, { command: "bash", args: forwarded });
  return launch.env;
}

function rejectDev(platform, env, args, expected, arch = "x64") {
  const unexpected = () => assert.fail("Invalid development arguments must not launch a process");
  assert.throws(() => runDev(platform, arch, env, args, unexpected), expected);
}

test.describe("Cross-platform development dispatcher", () => {
  test("Linux delegates every argument and environment unchanged to the container entrypoint", () => {
    const env = { MOM_GPU_BACKEND: "caller-policy", MOM_REUSE_BUILT_WORKER: "caller-policy" };
    const args = [ "npm", "test", "--", "cpu", '--config={"name":"quoted"}' ];
    linuxDev(env, args, args, containerScript, 17);
  });

  test("Windows builds selected workers incrementally then launches node without shell interpretation", () => {
    const env = { MOM_GPU_BACKEND: "nvidia", MOM_BUILD_JOBS: "4", Path: "C:\\Tools\\node;C:\\Windows\\System32" };
    const args = [ "node", "mom.js", '--config={"path":"C:\\a b","value":"& % !"}' ];
    const expected = args.slice(1), [ build, launch ] = dispatch("win32", env, args);
    assert.equal(build.command, "powershell.exe");
    assert.ok(build.args.includes("-File"));
    assert.ok(build.args.some(arg => arg.endsWith("build-windows-multicompiler.ps1")));
    assert.deepEqual(build.args.slice(-2), [ "-Backend", "nvidia" ]);
    assert.equal(build.env.Path, env.Path);
    assert.equal(build.args.some(arg => /package|docker|run\.sh|build\/dev/.test(arg)), false);
    assertFields(launch, { command: process.execPath, args: expected });
    assert.ok(launch.env.MOM_NATIVE_DIR?.endsWith(path.join("build", "win", "compilers")));
    assertFields(launch.env, { MOM_NATIVE_PATH_LAUNCHER_DEFAULT: undefined, MOM_GPU_TEST_VENDORS: "nvidia" });
    assert.ok(launch.env.Path?.endsWith(env.Path));
    assertRows([ build, launch ], ({ env }) =>
      assertFields(env, { MOM_NATIVE_PATH: undefined, MOM_BUILD_JOBS: "4" }));
    assert.equal(env.Path, "C:\\Tools\\node;C:\\Windows\\System32");
  });

  test("npm uses its exact executable script and preserves Windows paths, spaces and JSON", () => {
    const env = { npm_execpath: "C:\\Program Files\\nodejs\\node_modules\\npm\\bin\\npm-cli.js" };
    const args = [ "npm", "test", "--", '{"name":"a b","path":"C:\\data","meta":"&%"}' ];
    assert.deepEqual(windowsDevCommand(args, env), [ process.execPath, env.npm_execpath, ...args.slice(1) ]);
    assert.deepEqual(windowsDevCommand([ "NODE.EXE", "mom.js" ], {}), [ process.execPath, "mom.js" ]);
    assert.throws(() => windowsDevCommand(args, {}), /npm_execpath/);
    assert.throws(() => windowsDevCommand(args, { npm_execpath: "npm.cmd" }), /npm-cli\.js/);
    assert.deepEqual(windowsDevCommand([ "C:\\Program Files\\tool.exe", "&", '"JSON"' ], {}),
      [ "C:\\Program Files\\tool.exe", "&", '"JSON"' ]);
    assert.deepEqual(windowsDevCommand([ "C:\\Program Files\\tool.cmd", "a&b" ], {}),
      [ "cmd.exe", "/d", "/v:off", "/s", "/c", '""C:\\Program Files\\tool.cmd" "a&b""' ]);
    assert.throws(() => windowsDevCommand([ "tool.bat", '"unsafe"' ], {}), /safely preserve/);
  });

  test("no arguments builds then starts MoM on both platforms", () => {
    const [ , launch ] = dispatch("win32", {}, []);
    assertFields(launch, { command: process.execPath, args: [ "mom.js" ]});
    linuxDev({}, [], [ "node", "mom.js" ]);
  });

  test("batch commands use verbatim cmd.exe arguments with the safe wrapper", () => {
    const [ , launch ] = dispatch("win32", {}, [ "--exec", "C:\\Program Files\\tool.cmd", "a&b" ]);
    assertFields(launch, { command: "cmd.exe", windowsVerbatimArguments: true,
      args: [ "/d", "/v:off", "/s", "/c", '""C:\\Program Files\\tool.cmd" "a&b""' ]});
  });

  test("build failures prevent command launch and command failures retain their exit status", () => {
    for (const status of [ 37, null ]) {
      dispatch("win32", {}, [ "node", "mom.js" ], [ status ]);
    }
    dispatch("win32", {}, [ "node", "mom.js" ], [ 0, 42 ]);
    assert.throws(() => runDev("win32", "x64", {}, [], () => ({ status: null, error: new Error("ENOENT") })),
      /Windows builder.*ENOENT.*install-dev\.bat/);
    rejectDev("win32", {}, [ "npm", "test" ], /npm_execpath/);
  });

  test("Windows refuses unsafe unchecked reuse before starting any process", () => {
    rejectDev("win32", { MOM_REUSE_BUILT_WORKER: "1" }, [ "node", "mom.js" ], /unsupported in native development.*validates incremental caches/);
  });

  test("backend validation and test vendor narrowing match the Linux container defaults", () => {
    assert.equal(nativeDevEnvironment({})["MOM_GPU_TEST_VENDORS"], undefined);
    assert.equal(nativeDevEnvironment({ MOM_GPU_BACKEND: "INTEL_IGPU" })["MOM_GPU_TEST_VENDORS"], "intel");
    assert.equal(nativeDevEnvironment({ MOM_GPU_BACKEND: "all" })["MOM_GPU_TEST_VENDORS"], "intel,nvidia,amd");
    assert.equal(nativeDevEnvironment({ MOM_GPU_BACKEND: "opencl" })["MOM_GPU_TEST_VENDORS"], undefined);
    assert.equal(nativeDevEnvironment({ MOM_GPU_BACKEND: "amd", MOM_GPU_TEST_VENDORS: "intel" })["MOM_GPU_TEST_VENDORS"], "intel");
    assert.throws(() => nativeDevEnvironment({ MOM_GPU_BACKEND: "invalid" }), /Unknown MOM_GPU_BACKEND/);
    assert.throws(() => nativeDevEnvironment({ MOM_REUSE_BUILT_WORKER: "yes" }), /must be 0 or 1/);
    assert.throws(() => runDev("darwin", "x64", {}, []), /supports Linux/);
    assert.throws(() => runDev("win32", "arm64", {}, []), /Windows x86-64/);
  });

  test("runtime environment leaves addon, SDK and PATH selection to the existing compiler policy", () => {
    const root = "C:\\Project Files\\mom\\build\\win\\compilers";
    for (const backend of [ "intel", "all", "nvidia", "amd", "opencl", "intel_igpu" ]) {
      const env = windowsRuntimeEnvironment({ MOM_NATIVE_DIR: root, MOM_GPU_BACKEND: backend, Path: "caller-tools" });
      assertFields(env, { MOM_NATIVE_DIR: root, MOM_NATIVE_PATH: undefined, MOM_NATIVE_PATH_LAUNCHER_DEFAULT: undefined,
        Path: "caller-tools", PATH: undefined });
    }
    const custom = { MOM_NATIVE_DIR: root, MOM_NATIVE_PATH: "C:\\Custom Runtime\\mom.node",
      MOM_NATIVE_PATH_LAUNCHER_DEFAULT: "caller-default", PATH: "caller-tools", Path: "caller-tools" };
    assertFields(windowsRuntimeEnvironment(custom), { MOM_NATIVE_PATH: custom.MOM_NATIVE_PATH,
      MOM_NATIVE_PATH_LAUNCHER_DEFAULT: "caller-default", PATH: "caller-tools", Path: "caller-tools" });
    assert.equal(custom.Path, "caller-tools");
    assert.equal(windowsRuntimeEnvironment({ MOM_NATIVE_PATH: custom.MOM_NATIVE_PATH })["MOM_NATIVE_PATH_LAUNCHER_DEFAULT"], undefined);
  });

  test("npm build normalization is idempotent without removing runtime command PATH", () => {
    const npmCli = "C:\\Program Files\\nodejs\\node_modules\\npm\\bin\\npm-cli.js";
    const env = npmEnvironment("caller-tools", "win32", "C:\\work\\mom", npmCli, "dev");
    const callerPath = env.Path;
    for (let iteration = 0; iteration < 2; iteration++) {
      const [ build, launch ] = dispatch("win32", env, [ "npm", "test" ]);
      assertFields(build.env, { Path: "caller-tools", npm_package_json: undefined });
      assert.equal(launch.env.Path?.endsWith(callerPath), true);
    }
  });
});

test.describe("Native host development dispatch", () => {
  test("Linux host uses the shared source entrypoint and preserves command arguments", () => {
    const args = [ "node", "mom.js", "--host", "--", '{"path":"a b","meta":"& % ! $ `"}' ];
    const env = { MOM_DEV_HOST: "1", MOM_GPU_BACKEND: "nvidia", MOM_BUILD_JOBS: "4" };
    const runtime = linuxDev(env, args, args, hostScript);
    assertFields(runtime, { MOM_DEV_HOST: "1", MOM_GPU_BACKEND: "nvidia", MOM_GPU_TEST_VENDORS: "nvidia", MOM_BUILD_JOBS: "4" });
    assert.equal(env["MOM_DEV_HOST"], "1");
  });

  testRows("Linux host defaults to MoM and treats ordinary arguments as MoM arguments",
    [[], [ "mine", "config.json" ], [ "--", "--host", "value" ]],
    (args) => linuxDev({ MOM_DEV_HOST: "1" }, args, [ "node", "mom.js", ...args ], hostScript));

  test("host flags and separators are literal MoM arguments, not wrapper options", () => {
    for (const args of [[ "--host", "value" ], [ "--", "--host", "value" ], [ "--unknown", "value" ]]) {
      linuxDev({}, args, [ "node", "mom.js", ...args ]);
    }
    linuxDev({}, [ "node", "mom.js", "--host", "--", "--exec" ]);
  });

  testRows("npm configuration is not an undocumented host selection shortcut", [ "true", "false", "", "example.invalid" ],
    (value) => linuxDev({ npm_config_host: value }, [ "node", "mom.js" ]));

  test("Linux host shares backend validation and vendor narrowing with Windows", () => {
    for (const platform of [ "linux", "win32" ]) {
      const calls = dispatch(platform, { MOM_DEV_HOST: "1", MOM_GPU_BACKEND: "all" }, []);
      assertRows(calls, ({ env }) =>
        assertFields(env, { MOM_GPU_BACKEND: "all", MOM_GPU_TEST_VENDORS: "intel,nvidia,amd" }));
    }
    assert.equal(nativeDevEnvironment({})["MOM_GPU_BACKEND"], "intel");
    assert.equal(nativeDevEnvironment({ MOM_GPU_BACKEND: "amd", MOM_GPU_TEST_VENDORS: "custom" })["MOM_GPU_TEST_VENDORS"], "custom");
  });

  test("Linux host rejects unsupported architectures and invalid policy before spawning", () => {
    const env = { MOM_DEV_HOST: "1" };
    rejectDev("linux", env, [], /x86-64/, "arm64");
    rejectDev("linux", { ...env, MOM_GPU_BACKEND: "invalid" }, [], /Unknown MOM_GPU_BACKEND/);
    rejectDev("linux", { ...env, MOM_REUSE_BUILT_WORKER: "yes" }, [], /must be 0 or 1/);
    rejectDev("linux", { ...env, MOM_REUSE_BUILT_WORKER: "1" }, [], /unsupported in native development.*validates incremental caches/);
  });

  test("Linux host preserves source-entrypoint failures without separately launching the command", () => {
    for (const status of [ 29, null ]) {
      dispatch("linux", { MOM_DEV_HOST: "1" }, [ "node", "mom.js" ], [ status ]);
    }
    assert.throws(() => runDev("linux", "x64", { MOM_DEV_HOST: "1" }, [], () => ({ status: null, error: new Error("ENOENT") })), /ENOENT/);
  });

  test("Linux native build removes npm PATH scaffolding while preserving policy and caller environment", () => {
    const npm = npmEnvironment("/caller/tools", "linux", "/fixture/mom", "/fixture/npm/bin/npm-cli.js", "dev");
    const policy = { MOM_DEV_HOST: "1", MOM_LINUX_BUILD_COMPILER: "dpcpp-opencl" }, env = { ...npm, ...policy };
    const build = linuxDev(env, [], [ "node", "mom.js" ], hostScript);
    assertFields(build, { PATH: "/caller/tools", npm_package_json: undefined, ...policy });
    assertFields(env, { PATH: npm.PATH, npm_package_json: npm.npm_package_json });
  });

  testRows("Windows always builds natively regardless of the accepted host marker", [ undefined, "", "0", "1" ], (marker) => {
    const [ build, launch ] = dispatch("win32", { MOM_DEV_HOST: marker }, [ "mine", "config.json", "--host" ]);
    assert.equal(build.command, "powershell.exe");
    assertFields(launch, { command: process.execPath, args: [ "mom.js", "mine", "config.json", "--host" ]});
  });

  test("Linux host selection accepts only the environment marker", () => {
    for (const marker of [ undefined, "", "0", "1" ]) {
      linuxDev({ MOM_DEV_HOST: marker }, [], [ "node", "mom.js" ], marker === "1" ? hostScript : containerScript);
    }
    for (const platform of [ "linux", "win32" ]) {
      for (const marker of [ "yes", "true", "2", " 1", "1 " ]) {
        rejectDev(platform, { MOM_DEV_HOST: marker }, [], /MOM_DEV_HOST.*0 or 1/);
      }
    }
  });

  test("explicit Node/npm commands remain commands and generic commands require leading --exec", () => {
    for (const args of [[ "node", "mom.js", "--exec" ], [ "node.exe", "mom.js" ], [ "npm", "test", "--", "cpu" ],
      [ "npm.cmd", "run", "check" ], [ "--exec", "custom tool", "--", "a&b", "--host" ]]) {
      linuxDev({}, args, args[0] === "--exec" ? args.slice(1) : args);
    }
    linuxDev({}, [ "custom-tool", "value" ], [ "node", "mom.js", "custom-tool", "value" ]);
    for (const platform of [ "linux", "win32" ]) {
      for (const args of [[ "--exec" ], [ "--exec", "" ]]) {
        rejectDev(platform, {}, args, /command/i);
      }
    }
  });

  test("public npm entrypoint forwards host defaults and shell metacharacters without executing a builder", {
    skip: process.platform !== "linux", timeout: 30000,
  }, (t) => {
    const preload = path.join(plainTempDir(t, "mom-dev-public-npm-"), "capture.js");
    // Intercept only the dispatcher process: npm itself retains its real argv quoting boundary.
    fs.writeFileSync(preload, `"use strict";
if (process.argv[1] === ${JSON.stringify(path.join(repo, "scripts", "dev.js"))}) {
  require("node:child_process").spawnSync = (command, args, options) => {
    console.log("MOM_DEV_CAPTURE=" + JSON.stringify({command, args, host: options.env.MOM_DEV_HOST || null,
      backend: options.env.MOM_GPU_BACKEND, shell: options.shell || null}));
    return {status: 0};
  };
}
`);
    const literal = '{"path":"a b","meta":"& % ! $ ` ; >"}';
    for (const { args, host, forwarded } of [
      { args: [], host: null, forwarded: [ "node", "mom.js" ]},
      { args: [ "--", "mine", "config.json" ], host: null, forwarded: [ "node", "mom.js", "mine", "config.json" ]},
      { args: [ "--", "mine", "config.json", literal ], host: "1", forwarded: [ "node", "mom.js", "mine", "config.json", literal ]},
      { args: [], host: "1", forwarded: [ "node", "mom.js" ]},
      { args: [ "--", "--host", "--", literal ], host: null, forwarded: [ "node", "mom.js", "--host", "--", literal ]},
      { args: [ "--", "node", "mom.js", literal ], host: "1", forwarded: [ "node", "mom.js", literal ]},
      { args: [ "--", "npm", "test", "--", "cpu", literal ], host: null,
        forwarded: [ "npm", "test", "--", "cpu", literal ]},
      { args: [ "--", "--exec", "custom tool", literal ], host: "1", forwarded: [ "custom tool", literal ]},
    ]) {
      const result = spawnSync("npm", [ "run", "dev", ...args ], { cwd: repo, encoding: "utf8", timeout: 10000,
        env: { ...process.env, NODE_OPTIONS: `--require=${preload}`, MOM_GPU_BACKEND: "amd",
          MOM_REUSE_BUILT_WORKER: "0",
          MOM_DEV_HOST: host || "" }});
      assertFields(result, { error: undefined, status: 0 });
      assert.equal(/Unknown cli config/.test(result.stderr), false);
      const rows = result.stdout.split(/\r?\n/).filter(line => line.startsWith("MOM_DEV_CAPTURE="));
      assert.equal(rows.length, 1);
      assert.ok(rows[0]);
      const capture = JSON.parse(rows[0].slice("MOM_DEV_CAPTURE=".length));
      assertFields(capture, { command: "bash", host, backend: "amd", shell: null });
      assert.ok(capture.args[0].endsWith(host ? "scripts/multicompiler-entrypoint.sh" : "scripts/dev-container.sh"));
      assert.deepEqual(capture.args.slice(1), forwarded);
    }
  });
});
