"use strict";

const {
  test, assert, fs, path, spawnSync, assertFields, assertMatches, assertProperties, assertRows, assertThrowsEach,
  cxx, directoryTest, fixtureTest, mkdir, mockEnv, native, plainDirectoryTest, plainTempDir, read: readRepo,
  repo: repoRoot, sha256, tempDir, testCases, testRows, testValue, withEnv, writeFile, writeFiles: writeTree,
} = require("./common/host-test");
const { runInNewContext } = require("node:vm");
const policyModule = require("../compiler-policy");
const opts = require("../opts");
const gpuTuning = require("../gpu-tuning");
const helper = require("../helper");
const { testJobApi, discreteDevice, selectedDefinition, integratedPlan } = require("./common/gpu-fixtures");
const { PROGPOW_ALGOS } = require("../miner/algorithms");
const { hashTests, perfTests } = require("./vectors");
const { addDiscreteCases, addGenericCases } = require("./common/gpu-test-matrix");
const {
  cloneForDiscreteGpu, cloneForIntelIntegrated, cloneForOpenclSycl, openclSyclEnv, requestedVendors,
} = require("./common/gpu-test-modes");
const {
  createAlgoParamsReportCache,
  isMissingGpuOutput,
  maxCapturedOutputBytes,
  parseDiscreteGpuDevices, parseGpuDevices,
  runNode,
} = require("./common/miner-command");

const {
  asanFixtureFlags,
  asanFlags,
  compileCpp,
  cpp17,
  cppFixture,
  cppWarnings,
  expectRun,
  extractBetween,
  extractBlocks,
  extractCppBlock,
  noPie,
  readSyclSource,
  runCpp,
  spawnOk,
  writeCppProbe,
  writeFiles,
} = require("./common/cpp-source");

const syclRoot = path.join(repoRoot, "sycl");
const readSycl = relative => readRepo("sycl/" + relative);
const expandedSycl = (...files) => readSyclSource(path.join(syclRoot, ...files));
const skipWindows = { skip: process.platform === "win32" };
const linuxOnly = { skip: process.platform !== "linux" };
const skipNoCxx = { skip: process.platform === "win32" ? "requires a host C++ compiler" : false };
const cppTest = (name, fn) => test(name, skipNoCxx, fn);
const debugProbe = { flags: cpp17.O0, compileTimeout: 30000, timeout: 5000 };
const hostCompile = { compileTimeout: 30000, compiler: cxx };

// A probe with a single build always compiles its generated source last.
function runProbe(directory, name, body, { flags = cpp17.O2, ...options } = {}) {
  const { source, executable } = writeCppProbe(directory, name, body);
  return runCpp(executable, [ ...flags, source ], options);
}

// These native harnesses include fragments from the private fixture; others copy the .cpp beside them.
function buildNative(fixture, name, { flags = cpp17.O2, timeout, binary = name, include = []} = {}) {
  const includes = [ fixture, ...include ].map(dir => "-I" + dir);
  return compileCpp(path.join(fixture, binary), [ ...flags, ...includes, native(name + ".cpp") ], timeout);
}

function mutate(source, from, to) {
  const body = source.replace(from, to);
  assert.notEqual(body, source, `Missing mutation anchor: ${from}`);
  return body;
}

// Some controls accept any nonzero exit, but never a spawn failure, timeout or crash.
function expectFailure(executable, message, { args = [], timeout, stderr } = {}) {
  const result = spawnSync(executable, args, { encoding: "utf8", timeout });
  assert.equal(result.error, undefined, result.error?.message);
  assert.equal(result.signal, null, result.stderr);
  assert.notEqual(result.status, 0, message + "\n" + result.stdout + result.stderr);
  if (stderr) { assert.match(result.stderr, stderr); }
}

// Fixtures that compile production MOM_* on/off switches include the real parser.
function writeEnvFlagParser(fixture) {
  fs.writeFileSync(path.join(fixture, "mom_env_flag.inc"),
    extractCppBlock(readSycl("lib-internal.h"), "inline std::optional<bool> mom_env_flag("));
}

// Fixture executables finish in milliseconds; the limit only catches hangs. AddressSanitizer reports from the baseline
// (unfixed) cases took over two seconds on a loaded CI runner, so a tight limit made those cases flaky.
const FIXTURE_RUN_TIMEOUT = 20000;
const exceptionNames = [ "std::exception", "std::string", "unknown" ];

// A negative control must fail for the expected reason. The production path checks its own success trace.
function checkControl(executable, args, negative, stdout, stderr, timeout) {
  expectRun(executable, args, negative ? { timeout, status: 1, stderr } : { timeout, stdout });
}

function writeTransferGuard(fixture, library, extra = "") {
  fs.writeFileSync(path.join(fixture, "cleanup.inc"),
    extractBetween(library, "inline void sycl_log_cleanup_exception(", "sycl::device get_dev(") + extra);
}

function makeAddonTree(t, prefix, keys, sub = "") {
  const root = plainTempDir(t, prefix);
  writeTree(path.join(root, sub), keys.map(key => `${key}/mom.node`), "test");
  return root;
}

function expectedRuntimePath(root, key, ...tail) {
  const directory = path.join(root, key);
  return [ directory, path.join(directory, "hipSYCL"), ...tail ].join(path.delimiter);
}

// Keep the original case order and await each child before reusing fixture files.
async function runGroup(parent, heading, cases, runCase) {
  for (let first = 0; first < cases.length; first += 20) {
    await parent.test(heading, { concurrency: false }, async group => {
      for (const item of cases.slice(first, first + 20)) {
        assert.ok(item !== undefined);
        await runCase(group, item);
      }
    });
  }
}

// A row holds its diagnostic name followed by the fixture's actual command-line arguments.
function probeGroups(parent, executable, stdout, timeout) {
  return (heading, cases) => runGroup(parent, heading, cases, (group, [ name, ...args ]) =>
    group.test(name, () => expectRun(executable, args.map(String), { stdout, timeout })));
}

test.describe("Compiler policy and GPU contracts", { concurrency: false }, () => {
  test.describe("C++ fixture source extraction", () => {
    test("extracts nested bodies without counting comment or literal braces", () => {
      const body = String.raw`int probe() {
  // } ignored comment
  /* { ignored block */
  const char* text = "}";
  const char* raw = R"body({ ignored raw })body";
  if (text[0] == '}') { return raw[0]; }
  return 0;
}`;
      assert.equal(extractCppBlock(body + "\n// Changed documentation\nint next() {}", "int probe("), body + "\n");
    });

    test("rejects missing or duplicate declaration anchors", () => {
      assert.throws(() => extractCppBlock("int other() {}", "int probe("));
      assert.throws(() => extractCppBlock("int probe() {}\nint probe() {}", "int probe("));
    });

    test("rejects an unfinished body rather than returning a partial fixture", () => {
      assert.throws(() => extractCppBlock("int probe() { if (true) { }", "int probe("));
    });

    test("matches anchor tokens regardless of spacing or line wrapping", () => {
      const source = "static bool selected(int m,\n                     int n) { return m < n; }\n";
      assert.equal(extractCppBlock(source, "static bool selected(int m, int n) {"), source);
      assert.throws(() => extractCppBlock(source, "static bool selectedx("));
    });

    test("keeps anchor indentation significant to tell nested members apart", () => {
      const source = "struct A {\n  void run() { inner(); }\n};\nvoid run() { outer(); }\n";
      assert.equal(extractCppBlock(source, "void run("), "void run() { outer(); }\n");
      assert.equal(extractCppBlock(source, "  void run("), "  void run() { inner(); }\n");
    });

    test("includes a template header and ignores anchors in comments but not raw-string sources", () => {
      const source = "template <typename T>\n// Purpose comment.\nT twice(T v) { return v + v; }\n" +
        "/*\nT twice(T v) {}\n*/\nconst char* kernel = R\"K(\nint device_probe() { return 1; }\n)K\";\n";
      assert.equal(extractCppBlock(source, "T twice("),
        "template <typename T>\n// Purpose comment.\nT twice(T v) { return v + v; }\n");
      assert.equal(extractCppBlock(source, "int device_probe("), "int device_probe() { return 1; }\n");
    });

    plainDirectoryTest("command line prints each requested block in order", "mom-cpp-source-cli-", (fixture) => {
      const file = path.join(fixture, "source.cpp");
      fs.writeFileSync(file, "int a() { return 1; }\nint b() { return 2; }\n");
      const cli = path.join(__dirname, "common/cpp-source.js");
      const result = spawnOk(process.execPath, [ cli, file, "int b(", "int a(" ], { encoding: "utf8" });
      assert.equal(result.stdout, "int b() { return 2; }\nint a() { return 1; }\n");
      assert.notEqual(spawnSync(process.execPath, [ cli, file, "int c(" ], { encoding: "utf8" }).status, 0);
    });
  });

  test.describe("GPU vector coverage and availability diagnostics", { concurrency: false }, () => {
    test("C29 keeps CPU coverage bounded and discrete coverage end to end", () => {
      const portable = hashTests.filter(({ job, syclCpu }) => job.algo === "c29" && syclCpu);
      assert.equal(portable.length, 1);
      const portableVector = portable[0];
      assert.ok(portableVector);
      assert.equal(portableVector.portableOnly, true);
      assert.equal(portableVector.env?.["MOM_C29_TEST_EDGE"], "1");

      const discrete = hashTests.filter(({ gpu, job, portableOnly }) => gpu && job.algo === "c29" && !portableOnly);
      assert.deepEqual(discrete.map(({ job }) => job.proofsize).sort(), [ 32, 42 ]);
      assert.ok(discrete.every(({ env }) => !env?.["MOM_C29_TEST_EDGE"]));
    });

    testRows("GPU availability detection preserves actionable SYCL diagnostics", [
      [ true, [ "No device of requested type was found", "No SYCL GPU device is available",
        "SYCL GPU device unavailable", "No GPUs detected" ]],
      [ false, [ "XelisHashV3 SYCL error on device submission", "No GPU kernel was emitted after compiler error" ]],
    ], ([ missing, messages ]) => {
      assertRows(messages, (stderr) =>
        assert.equal(isMissingGpuOutput({ code: 1, signal: null, error: null, stdout: "", stderr }), missing, stderr));
    });
  });

  function selectPolicy(algo, gpu, platform = process.platform, nvidiaSm = null) {
    const selected = policyModule.selection(algo, gpu, platform, nvidiaSm);
    if (!selected) { throw new Error(`No compiler policy for ${algo}/${gpu}/${platform}`); }
    return selected;
  }

  const policy = { ...policyModule, selection: selectPolicy };

  function tunePearlJob(job, device) {
    const entry = gpuTuning.parseDeviceEntry(device, "pearlhash");
    gpuTuning.applyNativeJobTuning(job, entry, "pearlhash");
  }

  test.describe("Offline tooling, command output, and release launcher safety", { concurrency: false }, () => {
    test("npm tooling freezes exact dependencies in a maintained lockfile", () => {
      const packageJson = JSON.parse(readRepo("package.json"));
      const npmrc = Object.fromEntries(readRepo(".npmrc").split(/\r?\n/)
        .filter(line => line.includes("=")).map(line => line.split("=").map(part => part.trim())));
      const lock = JSON.parse(readRepo("package-lock.json"));
      assert.equal(lock.lockfileVersion, 3); assert.deepEqual(lock.packages[""].devDependencies, packageJson.devDependencies);
      assertProperties(npmrc, { "package-lock": "true", "save-exact": "true" });
      assertRows(Object.values(packageJson.devDependencies), (version) =>
        assert.match(version, /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/));
    });

    async function captureTails(source, markers) {
      const result = await runNode([ "-e", source.join("") ], { timeoutMs: 30000 });
      assertFields(result, { error: null, code: 0 });
      for (const [ stream, marker ] of Object.entries(markers)) {
        assert.ok(Buffer.byteLength(result[stream]) <= maxCapturedOutputBytes, stream);
        assert.ok(result[stream].endsWith(marker), marker);
      }
      return result;
    }

    test("miner command output capture retains bounded stdout and stderr tails", async () => {
      const stdoutMarker = "stdout-tail-marker";
      const stderrMarker = "stderr-tail-marker";
      // Emit the exact fixture bytes even when the runner replaces Node's stdio streams.
      const result = await captureTails([
        `process.stdout.write("old-output\\n" + "x".repeat(${maxCapturedOutputBytes}) + ${JSON.stringify(stdoutMarker)}, () => {`,
        `  process.stderr.write("old-error\\n" + "x".repeat(${maxCapturedOutputBytes}) + ${JSON.stringify(stderrMarker)}, () => {});`,
        "});",
      ], { stdout: stdoutMarker, stderr: stderrMarker });
      assert.doesNotMatch(result.stdout, /old-output/);
      assert.doesNotMatch(result.stderr, /old-error/);
    });

    test("miner command output capture bounds malformed UTF-8 without losing its tail", async () => {
      const marker = "malformed-output-tail-marker";
      await captureTails([
        `require("node:fs").writeFileSync(1, Buffer.alloc(${maxCapturedOutputBytes + 1024}, 0xff));`,
        `require("node:fs").writeFileSync(1, ${JSON.stringify(marker)});`,
      ], { stdout: marker });
    });

    test("failed output buffer replays a bounded formatted tail", () => {
      const source = [
        "for (let i = 0; i < 400; ++i) { console.error(\"debug %d %s\", i, \"x\".repeat(1024)); }",
        "console.error(\"output-buffer-tail-marker %s\", \"literal\");",
        "process.exitCode = 1;",
      ].join("");
      const result = expectRun(process.execPath, [
        "--require", path.join(repoRoot, "tests/common/test-output-buffer.js"), "-e", source,
      ], { cwd: repoRoot, status: 1, maxBuffer: 2 * 1024 * 1024,
        env: { ...process.env, NODE_TEST_FLUSH_BUFFERED_OUTPUT: "1" }});
      const header = "Suppressed debug output:\n";
      const headerIndex = result.stderr.indexOf(header);
      assert.ok(headerIndex >= 0);
      assert.match(result.stderr, /output-buffer-tail-marker literal/);
      assert.doesNotMatch(result.stderr, /debug 0/);
      assert.ok(result.stderr.length - headerIndex <= 256 * 1024 + header.length + 2);
    });

  });

  // Extract one top-level shell function by name, through its column-0 closing brace or paren.
  function shellFunction(source, name) {
    const matches = [[ "{", "}" ], [ "(", ")" ]].flatMap(([ open, close ]) => [ ...source.matchAll(
      new RegExp(`^${name}\\(\\)\\s*\\${open}\\n[\\s\\S]*?^\\${close}$`, "gm")) ]);
    assert.equal(matches.length, 1, `Missing or ambiguous shell function: ${name}`);
    const [ match ] = matches;
    assert.ok(match);
    return match[0] + "\n";
  }

  function installerTest(name, run) {
    test(name, skipWindows, t => run(t, readRepo("scripts/install-dev.sh")));
  }

  test.describe("Linux runtime packaging and native SDK installers", { concurrency: false }, () => {

    installerTest("Native SDK installer keeps public files readable with a restrictive caller umask", (t, installer) => {
      // Run the installer's top-level setup, which precedes its first function definition.
      const end = installer.search(/^[a-z_]+\(\)\s*[{(]$/m);
      assert.ok(end > 0);
      const setup = installer.slice(0, end);
      const temp = plainTempDir(t, "mom-sdk-permissions-");
      for (const mask of [ "077", "027" ]) {
        const destination = path.join(temp, mask);
        const result = spawnSync("bash", [ "-c", [
          `umask ${mask}`, setup,
          'mkdir "$MOM_FIXTURE_DEST"',
          'printf "public repository key\\n" > "$MOM_FIXTURE_DEST/key.asc"',
        ].join("\n") ], { encoding: "utf8", env: { ...process.env, MOM_FIXTURE_DEST: destination }});
        assert.equal(result.status, 0, "Installer setup must work without invoking any SDK or network");
        assert.equal(fs.statSync(destination).mode & 0o777, 0o755);
        assert.equal(fs.statSync(path.join(destination, "key.asc")).mode & 0o777, 0o644,
          "The unprivileged apt user must be able to read public repository keys");
      }
    });

    installerTest("Native DPC++ installer publishes a traversable SDK root", (t, installer) => {
      const temp = plainTempDir(t, "mom-dpcpp-permissions-");
      const payload = path.join(temp, "payload");
      fs.mkdirSync(path.join(payload, "bin"), { recursive: true });
      fs.mkdirSync(path.join(payload, "lib"));
      fs.writeFileSync(path.join(payload, "bin/clang++"), "#!/bin/sh\nexit 0\n", { mode: 0o755 });
      // Archive permissions model the published SDK, independent of the test caller's umask.
      for (const directory of [ payload, path.join(payload, "bin"), path.join(payload, "lib") ]) {
        fs.chmodSync(directory, 0o755);
      }
      fs.chmodSync(path.join(payload, "bin/clang++"), 0o755);
      const runtime = path.join(payload, "lib/libsycl.so.9");
      fs.writeFileSync(runtime, "fixture\n");
      fs.chmodSync(runtime, 0o644);
      const archive = path.join(temp, "fixture.tgz");
      assert.equal(spawnSync("tar", [ "-czf", archive, "-C", payload, "." ]).status, 0);
      const program = [
        "set -euo pipefail; umask 022",
        "dpcpp_ready() { return 1; }",
        'curl() { cp -- "$MOM_FIXTURE_ARCHIVE" "$WORKSPACE/dpcpp-fixture.tar.gz"; }',
        'verify_sha256() { test "$(sha256sum "$1" | cut -d " " -f1)" = "$2"; }',
        'replace_staged_directory() { mv -- "$1" "$2"; }',
        shellFunction(installer, "install_dpcpp").replaceAll("/opt/", `${temp}/`),
        "install_dpcpp",
      ].join("\n");
      const result = spawnSync("bash", [ "-c", program ], { encoding: "utf8", env: { ...process.env,
        WORKSPACE: temp, DPCPP_RELEASE: "fixture", DPCPP_ASSET: "fixture.tgz",
        DPCPP_SHA256: sha256(fs.readFileSync(archive)),
        MOM_FIXTURE_ARCHIVE: archive }});
      assert.equal(result.status, 0, "Actual installer staging must publish the verified fixture SDK");
      assert.equal(fs.statSync(path.join(temp, "dpcpp")).mode & 0o777, 0o755,
        "mktemp's private staging root must not become a root-only installed compiler");
      assert.equal(fs.statSync(path.join(temp, "dpcpp/bin/clang++")).mode & 0o111, 0o111);
    });

    installerTest("Native LLVM installer uses minimal mode while retaining development packages", (t, installer) => {
      const temp = plainTempDir(t, "mom-llvm-mode-");
      // Redirect SDK readiness probes: this fixture never inspects a real host SDK.
      const body = shellFunction(installer, "ensure_llvm")
        .replaceAll("/usr/bin/", `${temp}/bin/`).replaceAll("/usr/lib/", `${temp}/lib/`);
      const payload = "offline LLVM installer fixture\n";
      const digest = sha256(payload);
      const run = (source, version,
        hash = digest) => {
        const result = spawnSync("bash", [ "-c", [
          "set -euo pipefail",
          'record() { printf "%s\\t" "$@"; printf "\\n"; }',
          'apt_install() { record apt "$@"; }',
          'curl() { record curl "$@"; printf "offline LLVM installer fixture\\n" > "$WORKSPACE/llvm.sh"; }',
          'verify_sha256() { record verify "$@"; test "$(sha256sum "$1" | cut -d " " -f1)" = "$2"; }',
          'bash() { record installer "$@"; }',
          source, "ensure_llvm",
        ].join("\n") ], { encoding: "utf8", timeout: 5000, env: { ...process.env,
          WORKSPACE: temp, LLVM_VERSION: String(version), LLVM_INSTALLER_URL: "fixture://llvm.sh",
          LLVM_INSTALLER_SHA256: hash }});
        return { status: result.status, calls: result.stdout.trim().split("\n")
          .filter(Boolean).map(line => line.trimEnd().split("\t")) };
      };
      for (const version of [ 20, 21 ]) {
        const installerArgs = [ "installer", `${temp}/llvm.sh`, String(version) ];
        const expected = [
          [ "apt", "software-properties-common" ],
          [ "curl", "-fsSL", "--retry", "5", "fixture://llvm.sh", "-o", `${temp}/llvm.sh` ],
          [ "verify", `${temp}/llvm.sh`, digest ],
          installerArgs,
          [ "apt", `libclang-${version}-dev`, `libomp-${version}-dev`, `llvm-${version}-dev` ],
        ];
        const actual = run(body, version);
        assert.equal(actual.status, 0);
        assert.deepEqual(actual.calls, expected, `LLVM ${version} must verify before invoking minimal mode`);
        const unverified = run(body, version, "0".repeat(64));
        assert.notEqual(unverified.status, 0);
        assert.deepEqual(unverified.calls, expected.slice(0, 3)
          .map(call => call[0] === "verify" ? [ "verify", `${temp}/llvm.sh`, "0".repeat(64) ] : call));
        mkdir(path.join(temp, `lib/llvm-${version}/lib/cmake/llvm`));
        const writeTool = file => writeFile(path.join(temp, file), "fixture\n", 0o755);
        writeTool(`bin/clang-${version}`);
        assert.deepEqual(run(body, version).calls, expected,
          "A compiler and CMake directory without development files must be repaired");
        const required = [ `bin/clang++-${version}`, ...[
          "include/llvm/Support/Casting.h", "include/clang/AST/ASTContext.h",
          "lib/libLLVMCore.a", "lib/libclangBasic.a", "lib/cmake/llvm/LLVMConfig.cmake",
          "lib/cmake/clang/ClangConfig.cmake",
        ].map(file => `lib/llvm-${version}/${file}`) ];
        required.forEach(writeTool);
        const ready = run(body, version);
        assert.equal(ready.status, 0);
        assert.deepEqual(ready.calls, [], "An already-ready fake SDK must not invoke network or apt");
        for (const file of required) {
          const absolute = path.join(temp, file);
          fs.unlinkSync(absolute);
          const partial = run(body, version);
          assert.equal(partial.status, 0);
          assert.deepEqual(partial.calls, expected, `A missing ${file} must request repair`);
          writeTool(file);
        }
      }
    });

    installerTest("Native base installer includes native compression and TLS development packages once", (_t, installer) => {
      const result = spawnSync("bash", [ "-c", [ "set -euo pipefail", "BASE_INSTALLED=0",
        'apt_install() { printf "%s\\n" "$@"; }', shellFunction(installer, "install_base"),
        "install_base", "install_base" ].join("\n") ], { encoding: "utf8", timeout: 5000 });
      assert.equal(result.status, 0, result.stderr);
      assertRows([ "zlib1g-dev", "libssl-dev" ], (name) =>
        assert.equal(result.stdout.trim().split("\n").filter(value => value === name).length, 1,
          `Native builds and source-level diagnostics need ${name}`));
    });

    function runNodeInstaller(installer, prefix, component, commands, extra = {}) {
      const program = [ "set -euo pipefail", shellFunction(installer, "node_ready"),
        shellFunction(installer, component), ...commands ].join("\n").replaceAll("/usr/local", prefix);
      const env = { ...process.env, PATH: `${prefix}/bin:${process.env["PATH"]}`, NODE_VERSION: "24.15.0", ...extra };
      return spawnSync("bash", [ "-c", program ], { encoding: "utf8", env });
    }

    function writeNodePayload(root, variant, bundled = false) {
      const headers = path.join(root, "include/node");
      writeFile(path.join(root, "bin/node"), "#!/bin/sh\nprintf 'v24.15.0\\n'\n" +
        (variant === "missing-fuse" ? "" : "# NODE_SEA_FUSE_fce680ab2cc467b6e072b8b5df1996b2\n"), 0o755);
      writeTree(headers, [ "node.h", "common.gypi", "config.gypi" ]);
      writeFile(path.join(headers, "node_version.h"),
        `#define NODE_MAJOR_VERSION ${variant === "wrong-headers" ? 22 : 24}\n` +
        "#define NODE_MINOR_VERSION 15\n#define NODE_PATCH_VERSION 0\n");
      if (variant === "missing-header") { fs.unlinkSync(path.join(headers, "node.h")); }
      const bin = bundled ? mkdir(path.join(root, "lib/node_modules/npm/node_modules/node-gyp/bin")) : path.join(root, "bin");
      if (variant === "missing-cli") { return; }
      const version = [ "wrong-version", "wrong-gyp" ].includes(variant) ? "12.4.0" : "12.2.0";
      writeFile(path.join(bin, bundled ? "node-gyp.js" : "node-gyp"), variant === "broken-gyp" ?
        "#!/bin/sh\nexit 7\n" : `#!/bin/sh\nprintf 'v${version}\\n'\n`, 0o755);
    }

    installerTest("Native Node installer rejects mismatched SEA, build headers or node-gyp", (t, installer) => {
      const temp = plainTempDir(t, "mom-node-readiness-");
      const cases = [ "ready", "missing-fuse", "missing-header", "wrong-headers", "wrong-gyp", "broken-gyp" ];
      for (const name of cases) {
        writeNodePayload(temp, name);
        const result = runNodeInstaller(installer, temp, "install_node",
          [ "curl() { return 23; }", "install_node" ], { WORKSPACE: temp });
        assert.equal(result.status, name === "ready" ? 0 : 23, `Node readiness must reject ${name} before reuse`);
        const validate = runNodeInstaller(installer, temp, "validate_component", [ "validate_component node" ]);
        assert.equal(validate.status, name === "ready" ? 0 : 1, `Validate-only must reject ${name}`);
      }
    });

    installerTest("Native Node installer exposes bundled node-gyp without registry access", (t, installer) => {
      const temp = plainTempDir(t, "mom-bundled-node-gyp-");
      for (const variant of [ "ready", "wrong-version", "missing-cli" ]) {
        const root = path.join(temp, variant), prefix = path.join(root, "installed"),
          payload = path.join(root, "payload");
        writeNodePayload(payload, variant, true);
        const result = runNodeInstaller(installer, prefix, "install_node", [
          "curl() { :; }", "verify_sha256() { :; }",
          'tar() { mkdir -p "$MOM_FIXTURE_PREFIX"; cp -a "$MOM_FIXTURE_PAYLOAD/." "$MOM_FIXTURE_PREFIX/"; }',
          "npm() { echo 'unexpected registry install' >&2; return 43; }", "install_node",
          // The second call must reuse the validated installation without downloading again.
          "curl() { return 29; }", "install_node",
        ], { NODE_SHA256: "fixture", WORKSPACE: root, MOM_FIXTURE_PREFIX: prefix, MOM_FIXTURE_PAYLOAD: payload });
        assert.equal(result.status, variant === "ready" ? 0 : 1, `${variant}: ${result.stderr}`);
        assert.equal(fs.readlinkSync(path.join(prefix, "bin/node-gyp")),
          "../lib/node_modules/npm/node_modules/node-gyp/bin/node-gyp.js");
      }
    });

    installerTest("Native base validation requires both Linux packaging tools", (t, installer) => {
      const bash = spawnSync("bash", [ "-c", "command -v bash" ], { encoding: "utf8" });
      assert.equal(bash.status, 0);
      const program = `${shellFunction(installer, "validate_component")}validate_component base`;
      const temp = plainTempDir(t, "mom-base-validation-");
      for (const missing of [ "", "patchelf", "readelf" ]) {
        const bin = path.join(temp, missing || "complete");
        fs.mkdirSync(bin);
        for (const tool of [ "cmake", "ninja", "git", "patchelf", "readelf" ]) {
          if (tool !== missing) { fs.writeFileSync(path.join(bin, tool), "#!/bin/sh\nexit 0\n", { mode: 0o755 }); }
        }
        const result = spawnSync(bash.stdout.trim(), [ "-c", program ], { encoding: "utf8", env: { PATH: bin }});
        assert.equal(result.status, missing ? 1 : 0,
          `Base validation must ${missing ? `reject missing ${missing}` : "accept complete tools"}`);
      }
    });

  });

  test.describe("AdaptiveCpp toolchain identity and portable release workflows", { concurrency: false }, () => {

    installerTest("Native HIP linker recipe invalidates only the HIP toolchain identity", (_t, installer) => {
      const patch = path.join(repoRoot, "scripts/patches/adaptivecpp-cuda-unloading.patch");
      const patchHash = sha256(fs.readFileSync(patch));
      const identity = spawnSync("bash", [ "-c", [
        "set -euo pipefail",
        shellFunction(installer, "adaptivecpp_identity"),
        "adaptivecpp_identity cuda",
        "adaptivecpp_identity hip",
      ].join("\n") ], { encoding: "utf8", env: { ...process.env, SCRIPT_DIR: path.join(repoRoot, "scripts"),
        ADAPTIVECPP_COMMIT: "fixture", LLVM_VERSION: "21", CUDA_VERSION: "12-6",
        ROCM_VERSION: "7.1.1", ADAPTIVECPP_RECIPE_VERSION: "1" }});
      assert.equal(identity.status, 0, "Toolchain identity must evaluate without an SDK");
      const identities = identity.stdout.trim().split("\n");
      assert.equal(identities.length, 2, "Both compiler identities must be emitted");
      const [ cuda, hip ] = identities;
      assert.equal(cuda, `fixture:21:cuda:12-6:1:${patchHash}`, "CUDA identity must remain byte-identical");
      assert.ok(hip?.startsWith("fixture:21:hip:7.1.1:"), "HIP identity must retain its SDK binding");
      assert.notEqual(hip, "fixture:21:hip:7.1.1:1:none", "HIP must reject the old versioned-linker SDK");
    });

    test("portable x86 CPU flags use the baseline while developer builds stay native", {
      skip: process.platform === "win32" || process.arch !== "x64",
    }, () => {
      const script = path.join(repoRoot, "scripts/cpu-cflags.sh");
      const flags = portable => {
        const env = { ...process.env, MOM_PORTABLE_BUILD: portable };
        delete env["MOM_CPU_MARCH"];
        return spawnOk("bash", [ script ], { cwd: repoRoot, encoding: "utf8", env }).stdout;
      };
      const portable = flags("1");
      assert.equal(portable.trim(), "-march=x86-64 -mtune=generic -maes");
      assert.doesNotMatch(portable, /native|avx(?:2|512)|multiversion|multipath/i);
      assert.equal(flags("0").trim(), "-march=native");
    });

    // Run the real launcher in a private Git checkout with a fake Docker CLI first on PATH.
    function devContainerFixture(t, prefix, docker) {
      const temp = plainTempDir(t, prefix);
      const fakeBin = path.join(temp, "bin");
      const script = path.join(temp, "scripts/dev-container.sh");
      fs.mkdirSync(path.dirname(script), { recursive: true });
      fs.copyFileSync(path.join(repoRoot, "scripts/dev-container.sh"), script);
      writeFile(path.join(fakeBin, "docker"), docker, 0o755);
      spawnOk("git", [ "init", "-q" ], { cwd: temp, encoding: "utf8" });
      return { temp, script, PATH: [ fakeBin, process.env["PATH"] || "" ].join(path.delimiter) };
    }

    test("scripts/dev-container.sh keeps process locks in private Git metadata", skipWindows, (t) => {
      const { temp, script, PATH } = devContainerFixture(t, "mom-r-sh-lock-test-", "#!/bin/sh\nexit 1\n");
      const result = spawnSync("bash", [ script ], { cwd: temp, encoding: "utf8", env: { ...process.env, PATH }});
      assert.equal(result.status, 1, result.stderr);
      assert.match(result.stderr, /Docker buildx is required/);
      assert.equal(fs.existsSync(path.join(temp, ".git", "mom-locks",
        `mom-r-sh-${process.getuid?.()}.build.lock`)), true);
    });

    test("scripts/dev-container.sh keeps OpenCL out of GPU vendors and forwards controls once", skipWindows, (t) => {
      const { temp, script, PATH } = devContainerFixture(t, "mom-r-sh-opencl-test-", [
        "#!/bin/sh",
        'printf "%s\\n" "$1:$2" >> "$MOM_TEST_DOCKER_EVENTS"',
        'case "$1:$2" in',
        "  buildx:version|buildx:prune) exit 0 ;;",
        '  buildx:build) printf \'%s\\n\' "$@" > "$MOM_TEST_DOCKER_BUILD"; exit 0 ;;',
        '  image:inspect) exit "$MOM_TEST_IMAGE_MISSING" ;;',
        "  container:inspect) exit 1 ;;",
        "  run:*)",
        '    shift; printf \'%s\\n\' "$@" > "$MOM_TEST_DOCKER_ARGS"',
        '    case " $* " in',
        '      *" --entrypoint "*) printf \'%s\\n\' "$@" > "$MOM_TEST_DOCKER_PROBE"; exit "$MOM_TEST_TOOLS_MISSING" ;;',
        "    esac",
        "    exit 0 ;;",
        "esac",
        "exit 1",
      ].join("\n"));
      const dockerFiles = Object.fromEntries([ "ARGS", "EVENTS", "PROBE", "BUILD" ].map(key =>
        [ "MOM_TEST_DOCKER_" + key, path.join(temp, "docker-" + key.toLowerCase()) ]));
      const readDocker = key => fs.readFileSync(dockerFiles["MOM_TEST_DOCKER_" + key], "utf8").trim().split(/\r?\n/);
      const verthashData = writeFile(path.join(temp, "verthash.dat"), "fixture");
      const env = {
        ...Object.fromEntries(Object.entries(process.env).filter(([ key ]) => !key.startsWith("MOM_"))),
        ...dockerFiles,
        PATH,
        MOM_VERTHASH_DATA: verthashData,
        MOM_GPU_BACKEND: "opencl",
        MOM_NEXAPOW_PROFILE: "1",
        MOM_DOCKER_GPUS: "0",
        MOM_CONTAINER_CPUS: "2",
        MOM_CONTAINER_MEMORY: "4g",
        MOM_CONTAINER_NETWORK: "none",
        MOM_CONTAINER_PIDS: "256",
        MOM_TEST_IMAGE_MISSING: "0",
        MOM_TEST_TOOLS_MISSING: "0",
      };
      spawnOk("bash", [ script, "npm", "test", "--", "gpu" ], { cwd: temp, encoding: "utf8", env });
      const args = readDocker("ARGS");
      assert.deepEqual(args.filter((arg) => arg.startsWith("MOM_GPU_BACKEND")), [ "MOM_GPU_BACKEND=opencl" ]);
      assert.equal(args.some((arg) => arg.startsWith("MOM_GPU_TEST_VENDORS")), false);
      assert.equal(args.includes("MOM_NEXAPOW_PROFILE"), true);
      assert.deepEqual(args.filter((arg) => arg.startsWith("MOM_VERTHASH_DATA")),
        [ "MOM_VERTHASH_DATA=/verthash.dat" ]);
      assert.equal(args.includes("--device"), false);
      assert.equal(args.includes(`type=bind,source=${verthashData},target=/verthash.dat,readonly`), true);
      assert.equal(args.includes("--privileged"), false);
      assert.deepEqual(args.filter((_arg, index) => args[index - 1] === "--cap-add"),
        [ "CHOWN", "DAC_OVERRIDE", "FOWNER" ]);
      for (const [ flag, value ] of Object.entries({
        "--cap-drop": "ALL", "--security-opt": "no-new-privileges:true", "--cpus": "2", "--memory": "4g",
        "--memory-swap": "4g", "--pids-limit": "256", "--network": "none",
      })) {
        assert.ok(args.includes(flag), flag);
        assert.equal(args[args.indexOf(flag) + 1], value, flag);
      }
      assert.equal(args.some((arg) => arg.startsWith("MOM_CONTAINER_")), false);
      // An existing image is kept with or without explicit worker reuse; forced and missing images rebuild.
      for (const variant of [ "reuse-image", "forced-image", "missing-image", "missing-tools", "ordinary-image" ]) {
        fs.writeFileSync(dockerFiles.MOM_TEST_DOCKER_EVENTS, "");
        const reuse = !variant.startsWith("ordinary");
        const runEnv = { ...env, MOM_GPU_BACKEND: "all", MOM_REUSE_BUILT_WORKER: reuse ? "1" : "0",
          MOM_REBUILD_DEV_IMAGE: variant === "forced-image" ? "1" : "0",
          MOM_TEST_IMAGE_MISSING: variant === "missing-image" ? "1" : "0",
          MOM_TEST_TOOLS_MISSING: variant === "missing-tools" ? "1" : "0" };
        spawnOk("bash", [ script, "npm", "run", "build:release", "--", "--package-only" ], {
          cwd: temp, encoding: "utf8", timeout: 10000, env: runEnv,
        }, variant);
        const events = readDocker("EVENTS");
        const rebuild = [ "forced-image", "missing-image" ].includes(variant);
        assert.equal(events.filter(event => event === "buildx:build").length,
          rebuild ? 4 : variant === "missing-tools" ? 1 : 0, variant);
        assert.equal(events.includes("buildx:prune"), false, variant);
        assert.equal(events.filter(event => event.startsWith("run:")).length, rebuild ? 1 : 2, variant);
        if (!rebuild) {
          const probe = readDocker("PROBE");
          assert.ok(probe.includes("--read-only") && probe.includes("no-new-privileges:true"));
          assert.equal(probe[probe.indexOf("--network") + 1], "none");
          assert.deepEqual(probe.slice(-2),
            [ "-ec", "command -v patchelf >/dev/null && command -v readelf >/dev/null" ]);
        }
        if (variant === "missing-tools") {
          const repair = readDocker("BUILD");
          assert.equal(repair[repair.indexOf("--target") + 1], "release-tools");
          assert.ok(repair.includes("MOM_RELEASE_TOOLS_BASE=mom-build-multicompiler"));
        }
        const launched = readDocker("ARGS");
        assert.deepEqual(launched.slice(-6), [ "mom-build-multicompiler", "npm", "run", "build:release", "--", "--package-only" ]);
        assert.ok(launched.includes("MOM_REUSE_BUILT_WORKER"));
      }
    });

  });

  test.describe("Bounded vectors and integrated GPU coverage", { concurrency: false }, () => {
    test("GPU vendor selections keep canonical order, subsets and deduplication", (t) => {
      mockEnv(t, { MOM_GPU_TEST_VENDORS: undefined, MOM_GPU_BACKEND: "opencl" });
      for (const [ selected, expected ] of [
        [ "AMD, intel,NVIDIA,AMD", [ "intel", "nvidia", "amd" ]],
        [ "nvidia,amd,nvidia", [ "nvidia", "amd" ]],
        [ "amd,intel,intel", [ "intel", "amd" ]],
        [ "all", [ "intel", "nvidia", "amd" ]],
      ]) {
        assert.equal(typeof selected, "string");
        process.env["MOM_GPU_TEST_VENDORS"] = selected;
        assert.deepEqual(requestedVendors(), expected);
      }
      process.env["MOM_GPU_TEST_VENDORS"] = "amd,unknown";
      assert.throws(requestedVendors, /Unknown MOM_GPU_TEST_VENDORS/);
      delete process.env["MOM_GPU_TEST_VENDORS"];
      assert.deepEqual(requestedVendors(), []);
      process.env["MOM_GPU_BACKEND"] = "intel";
      assert.deepEqual(requestedVendors(), [ "intel" ]);
    });

    test("GPU discrete matrix canonicalizes shuffled vendors without renumbering devices", async (t) => {
      t.mock.method(policyModule, "selection", () => ({ backend: "sycl" }));
      const plan = new Map();
      const discovered = [];
      const ids = { intel: "gpu8", nvidia: "gpu4", amd: "gpu2" };
      await addDiscreteCases(plan, "octopus", [ "amd", "nvidia", "intel", "amd" ], async (algo, vendor) => {
        discovered.push(vendor);
        const dev = ids[vendor];
        assert.ok(dev);
        return discreteDevice(algo, dev, `${vendor} GPU`);
      });
      assert.deepEqual(discovered, [ "intel", "nvidia", "amd" ]);
      const cases = plan.get("sycl")?.discrete;
      assert.ok(cases);
      assert.deepEqual(cases.map(({ name }) => name.split(":")[0]), [ "intel gpu8", "nvidia gpu4", "amd gpu2" ]);
      for (const entry of cases) {
        const selected = selectedDefinition(entry);
        assert.ok(selected.job.dev?.startsWith(entry.name.split(":")[0]?.split(" ")[1] || "missing"));
        assert.equal(selected.job["backend"], "sycl");
      }
      await assert.rejects(addDiscreteCases(new Map(), "octopus", [ "unknown" ], async () => {
        throw new Error("Unknown vendors must not reach discovery");
      }), /Unknown GPU matrix vendors/);
    });

    test("GPU generic matrix sorts shuffled discoveries while preserving IDs and within-vendor order", async (t) => {
      t.mock.method(policyModule, "selection", () => ({ backend: "sycl" }));
      t.mock.method(policyModule, "workerEnv", () => ({}));
      const devices = [
        { dev: "gpu3", description: "AMD Radeon fixture", integrated: false },
        { dev: "gpu9", description: "NVIDIA fixture", integrated: false },
        { dev: "gpu8", description: "Intel(R) fixture", integrated: false },
        { dev: "gpu0", description: "Other fixture", integrated: false },
        { dev: "gpu2", description: "Intel fixture", integrated: false },
      ];
      const original = devices.map(({ dev }) => dev);
      const plan = new Map();
      await addGenericCases(plan, "octopus", {
        openclGpu: async (algo) => ({ skipped: false, devices,
          params: { [algo]: devices.map(({ dev }) => dev).join(",") }}),
        openclCpu: async () => ({ skipped: true, reason: "Fixture CPU unavailable" }),
        intelIntegrated: async () => ({ skipped: true, reason: "Fixture integrated GPU unavailable" }),
      });
      const cases = plan.get("sycl")?.serial.filter(({ name }) => name.startsWith("OpenCL "));
      assert.ok(cases);
      assert.deepEqual(cases.map(({ name }) => name.split(":")[0]), [
        "OpenCL intel gpu8", "OpenCL intel gpu2", "OpenCL nvidia gpu9", "OpenCL amd gpu3", "OpenCL other gpu0",
      ]);
      assert.deepEqual(devices.map(({ dev }) => dev), original);
      const selectedIds = cases.map((entry) => {
        const selected = selectedDefinition(entry);
        assert.equal(selected.job["backend"], "sycl-opencl");
        assert.equal(selected.env?.["MOM_GPU_BACKEND"], "opencl");
        assert.equal(typeof selected.job.dev, "string");
        return selected.job.dev.match(/^gpu\d+/)?.[0];
      });
      assert.deepEqual(selectedIds, [ "gpu8", "gpu2", "gpu9", "gpu3", "gpu0" ]);
    });

    test("Discrete Octopus vectors select the full DAG test path", (t) => {
      t.mock.method(policyModule, "workerEnv", (algo, env) => {
        assert.equal(algo, "__control__");
        assertFields(env, { MOM_GPU_BACKEND: "opencl", MOM_OPENCL_DEVICE_TYPE: "cpu" });
        return { ONEAPI_DEVICE_SELECTOR: "opencl:cpu" };
      });
      const octopus = hashTests.find(({ job }) => job.algo === "octopus");
      assert.ok(octopus, "the real Octopus vector must exist");
      const original = JSON.stringify(octopus);
      for (const vendor of [ "intel", "nvidia", "amd" ]) {
        for (const backend of [ "sycl", "sycl-native", "native" ]) {
          const copy = cloneForDiscreteGpu(octopus, vendor, "gpu2", backend);
          assertFields(copy.env, {
            MOM_OCTOPUS_TEST_FULL_DAG: "1", MOM_OCTOPUS_TEST_NATIVE: backend === "sycl-native" ? "1" : undefined,
            MOM_GPU_BACKEND: vendor, MOM_NATIVE_PATH: undefined, MOM_NATIVE_PATH_LAUNCHER_DEFAULT: undefined,
          }, `${vendor}/${backend}`);
          assert.ok(Object.hasOwn(copy.env || {}, "MOM_NATIVE_PATH"));
          assert.equal(copy.job["backend"], backend);
        }
      }

      const noDag = { MOM_OCTOPUS_TEST_FULL_DAG: undefined, MOM_OCTOPUS_TEST_NATIVE: undefined };
      assertFields(cloneForOpenclSycl(octopus, "gpu2", "cpu").env, { ...noDag, ONEAPI_DEVICE_SELECTOR: "opencl:cpu" });
      const intelIntegrated = cloneForIntelIntegrated(octopus, "gpu2", "sycl-native");
      assertFields(intelIntegrated.env, {
        MOM_GPU_BACKEND: "intel_igpu", MOM_OCTOPUS_TEST_FULL_DAG: undefined, MOM_COMPILER_POLICY_STRICT: "1",
      });
      assert.equal(intelIntegrated.job["backend"], "sycl-native");

      for (const algo of PROGPOW_ALGOS) {
        const definition = hashTests.find(({ job, syclCpu }) => job.algo === algo && syclCpu);
        assert.ok(definition, `the portable ${algo} vector must exist`);
        const integrated = cloneForIntelIntegrated(definition, "gpu2", "sycl-native");
        assert.equal(integrated.timeoutMs, 3 * 60 * 60 * 1000);
      }

      const etchash = hashTests.find(({ job }) => job.algo === "etchash");
      assert.ok(etchash, "the real Etchash vector must exist");
      const etchashCopy = cloneForDiscreteGpu(etchash, "amd", "gpu2", "sycl");
      assertFields(etchashCopy.env ?? {}, noDag, "Etchash");
      const integratedEtchash = cloneForIntelIntegrated(etchash, "gpu2", "sycl");
      assert.equal(integratedEtchash.timeoutMs, 3 * 60 * 60 * 1000);
      assert.equal(JSON.stringify(octopus), original);
    });

    test("bounded CPU gold and geometry never replace GPU or integrated vectors", (
      t,
    ) => {
      t.mock.method(policyModule, "workerEnv", () => ({}));
      const definitions = hashTests.filter(({ syclCpuExpected }) => syclCpuExpected !== undefined);
      assert.equal(definitions.length, 8);
      for (const definition of definitions) {
        const original = JSON.stringify(definition);
        const cpu = cloneForOpenclSycl(definition, "cpu1", "cpu");
        assert.equal(cpu.expected, definition.syclCpuExpected);
        assert.equal(cpu.env?.["MOM_SYCL_PORTABLE_TEST"], "1");
        for (const gpu of [ cloneForOpenclSycl(definition, "gpu2", "gpu"),
          cloneForDiscreteGpu(definition, "intel", "gpu2", "sycl"),
          cloneForIntelIntegrated(definition, "gpu2", "sycl") ]) {
          assert.equal(gpu.expected, definition.expected);
          assert.notEqual(gpu.env?.["MOM_SYCL_PORTABLE_TEST"], "1");
        }
        assert.equal(JSON.stringify(definition), original);
      }
    });

    cppTest("Verthash bounded CPU/iGPU fixture checks its route and independent scalar gold", (t) => {
      const source = readSycl("verthash/verthash.cpp");
      const compactHelpers = extractBlocks(readSycl("lib-internal.h"), [
        "inline std::optional<bool> mom_env_flag(", "inline bool is_integrated_gpu(",
        "inline bool mom_portable_test_requested(", "inline bool mom_compact_correctness_test(",
      ], "\n");
      const { fixture, source: routeSource } = cppFixture(
        t, "mom-verthash-small-", "verthash-test-route.cpp", "route", "route.cpp");
      writeFiles(fixture, {
        "verthash_state_for.inc": `${compactHelpers}\n${extractCppBlock(source, "static State& state_for(")}`,
      });
      for (const [ file, marker ] of [
        [ routeSource, "verthash-test-route:passed" ],
        [ path.join(__dirname, "reference/verthash-small.cpp"), "verthash-small-reference:passed" ],
      ]) {
        const run = runCpp(path.join(fixture, path.basename(file, ".cpp")), [ ...cpp17.O2, file ],
          { compileTimeout: 30000, timeout: 10000 });
        assert.equal(run.stdout.trim(), marker);
      }
    });

    cppTest("Verthash line-layout default resolves per compiler profile, AdaptiveCpp CUDA included", (t) => {
      // SM 7.0 runs the AdaptiveCpp CUDA worker, so the NVIDIA list must be reachable there and not only under DPC++.
      const source = readSycl("verthash/verthash.cpp");
      const lineLayout = readSycl("nvidia-features.h").match(/^constexpr bool verthash_line_layout\(const int sm\) \{[^\n]*\}$/m);
      assert.ok(lineLayout);
      const directory = plainTempDir(t, "mom-verthash-lines-"), file = path.join(directory, "lines.cpp");
      fs.writeFileSync(file, `#include <initializer_list>
#include "fault-harness.h"
static int capability = 0;
namespace mom::nvidia {
inline int compute_capability(const sycl::device&) noexcept { return capability; }
${lineLayout[0]}
}
inline bool mom_is_hip(const sycl::device&) { return false; }
inline bool mom_is_bmg_g21(const sycl::device&) { return false; }
inline bool mom_is_linux_alchemist(const sycl::device&) { return false; }
${extractCppBlock(source, "inline bool line_layout_measured(")}
int main() {
  const sycl::device device;
  for (const int sm : { 61, 70, 75, 86, 89, 120 }) {
    capability = sm;
    if (line_layout_measured(device)) std::printf("%d ", sm);
  }
  std::printf("\\n");
}
`);
      for (const [ name, defines, expected ] of [
        [ "acpp-cuda", [ "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_ADAPTIVECPP_CUDA" ], "61 70 86 120" ],
        [ "dpcpp-cuda", [ "MOM_SYCL_HAS_CUDA" ], "61 70 86 120" ],
        [ "acpp-hip", [ "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_HAS_HIP" ], "" ],
        [ "portable", [ "MOM_SYCL_PORTABLE_OPENCL" ], "" ],
      ]) {
        const run = runCpp(path.join(directory, name), [ ...cpp17.O2, ...defines.map(v => "-D" + v), file ],
          { compileTimeout: 30000, timeout: 10000 });
        assert.equal(run.stdout.trim(), expected, name);
      }
    });

    cppTest("Etchash bounded CPU gold matches the independent scalar reference", (t) => {
      const directory = plainTempDir(t, "mom-etchash-small-");
      const run = runCpp(path.join(directory, "reference"), [ "-std=c++17", "-O2", "-I", path.join(repoRoot, "xmrig"),
        path.join(__dirname, "reference/etchash-small.cpp"), path.join(syclRoot, "etchash/ethash.cpp"),
        path.join(repoRoot, "xmrig/base/crypto/sha3.cpp"), path.join(repoRoot, "xmrig/base/crypto/keccak.cpp") ],
      { compileTimeout: 30000, timeout: 10000 });
      assert.equal(run.stdout.trim(), "etchash-small-reference:passed");
    });

    test("portable CPU emulation timeout is isolated from native CPU and GPU clones", (
      t,
    ) => {
      const definition = hashTests.find(({ job, syclCpu }) => syclCpu && job.algo === "kawpow");
      assert.ok(definition, "the real portable KawPow vector must exist");
      const original = JSON.stringify(definition);
      const expectedHash = definition.expected, expectedBlob = definition.job.blob_hex;
      const baseTimeout = Math.max(definition.timeoutMs || 0, 15 * 60 * 1000);
      t.mock.method(policyModule, "workerEnv", () => ({}));
      mockEnv(t, { MOM_RELEASE_EMULATE_INTEL_CPU: undefined });
      t.after(() => assert.equal(JSON.stringify(definition), original,
        "cloning a portable vector must not mutate its input or hashes"));

      const clones = [];
      const check = (copy, timeoutMs, expected, flags) => {
        assertFields(copy, { timeoutMs, ...flags });
        clones.push([ copy, expected ]);
      };
      check(cloneForOpenclSycl(definition, "gpu2", "cpu"), baseTimeout, definition.syclCpuExpected);
      process.env["MOM_RELEASE_EMULATE_INTEL_CPU"] = "1";
      check(cloneForOpenclSycl(definition, "gpu2", "cpu"), 60 * 60 * 1000, definition.syclCpuExpected, { gpu: false });
      check(cloneForOpenclSycl(definition, "gpu2", "gpu"), baseTimeout, expectedHash, { gpu: true });
      check(cloneForDiscreteGpu(definition, "nvidia", "gpu2", "sycl"), definition.timeoutMs, expectedHash);
      check(cloneForIntelIntegrated(definition, "gpu2", "sycl-native"), 3 * 60 * 60 * 1000, expectedHash);
      for (const [ copy, expected ] of clones) {
        assert.equal(copy.expected, expected);
        assert.equal(copy.job.blob_hex, expectedBlob);
      }
    });

    test("RandomX resume fixture tolerates cold setup but still diagnoses a stalled phase", async () => {
      const addon = readRepo("tests/native-addon.js");
      // Evaluate the worker helper in the same VM so its deadline uses the simulated clock.
      const helpers = `const runCoreWorker = ${require("./common/rest-worker").runWorker.toString()};\n` +
        extractBetween(addon, "const rxJob =", "test.describe(");
      const fixture = extractBetween(addon,
        'test("native RandomX labels its first result and resumes the same job"', "\n  });", { inclusiveEnd: true });

      const run = async (body, { stall = false, expectedTimeout = 0 } = {}) => {
        let now = 0;
        let nextId = 0;
        const closeTimes = [];
        let outcome = Promise.resolve();
        const timers = new Map();
        const schedule = (callback, delay) => {
          const id = ++nextId;
          timers.set(id, { at: now + delay, callback });
          return id;
        };
        class Worker {
          constructor(progress, complete) {
            this.progress = progress;
            this.complete = complete;
          }

          sendToCpp(name, job = {}) {
            if (name === "test" && !stall) {
              schedule(() => this.progress("test", { result: "fixture-hash" }), 13000);
            } else if (name === "job") {
              schedule(() => this.progress("result", {
                job_id: job["job_id"] || "", nonce: "00000000", hash: "fixture-hash",
              }), 100);
            } else if (name === "close") {
              closeTimes.push(now);
              schedule(this.complete, 0);
            }
          }
        }
        runInNewContext(helpers + body, {
          assert, core: { AsyncWorker: Worker }, setTimeout: schedule,
          clearTimeout: (id) => timers.delete(id),
          test: (name, options, execute) => {
            assert.match(name, /RandomX labels/);
            assert(options.timeout > 30000 && options.timeout <= 60000);
            outcome = execute();
          },
        });
        for (let count = 0; timers.size; ++count) {
          assert(count < 10, "fixture must finish with bounded work");
          const next = [ ...timers ].sort((a, b) => a[1].at - b[1].at)[0];
          assert(next);
          timers.delete(next[0]);
          now = next[1].at;
          next[1].callback();
        }
        if (expectedTimeout) {
          await assert.rejects(outcome, /timed out in phase test/);
        } else {
          await outcome;
        }
        assert.deepEqual(closeTimes, [ expectedTimeout || 13200 ], "fixture closes once at the deadline or after both results");
      };
      await run(fixture);
      await run(mutate(fixture, "timeoutMs: 30000,", "timeoutMs: 10000,"), { expectedTimeout: 10000 });
      await run(fixture, { stall: true, expectedTimeout: 30000 });
    });

    for (const [ algo, deadline, kind, success ] of [
      [ "qpow", 300000, "slice", /NONCE_SLICE algo=qpow/ ],
      [ "autolykos2", 720000, "batch", /NONCE_BATCH_COMPLETE layouts=1/ ],
    ]) {
      test(`${algo} worker deadline includes cooperative teardown`, () => {
        const env = { ...process.env, MOM_NATIVE_PATH: require.resolve("./common/batch-worker-fixture"),
          MOM_FISHHASH_COOP: "1", MOM_FISHHASH_FULL_TEST: undefined };
        const probe = (delay, options, ...args) => expectRun(process.execPath,
          [ require.resolve("./fishhash-batch"), "--worker", algo, String(delay), ...args ],
          { env, timeout: 10000, ...options });
        probe(deadline - 1, { stdout: success });
        probe(deadline + 1, { status: 1, stderr: `Nonce-${kind} validation timed out\n` });
        if (algo === "autolykos2") {
          probe(deadline + 1, { status: 1, stderr: "Batch/scalar digest mismatch\n" }, "mismatch");
        }
      });
    }

    test("FiroPoW is benchmarked past its terminal-epoch height", () => {
      // The DAG stops growing at FIROPOW_TERMINAL_HEIGHT (sycl/kawpow/epoch.h), where admission.h static_asserts
      // the admitted dataset size; a benchmark below it would measure a smaller DAG than every live job.
      const { height } = testJobApi().prepareBenchmarkJob({ algo: "firopow", dev: "gpu1", blob_hex: "00".repeat(40) });
      assert.ok(Number(height) >= 1205100, `the FiroPoW benchmark height ${height} is below the live DAG's`);
    });

    test("card-class memory floors admit a card whose driver keeps part of its nominal memory", skipWindows, (t) => {
      // Reported sizes: CUDA on an 8 GB RTX 3060 Ti (WSL2 rental), deviceQuery's 8 GB RTX 2070, 6 GB RTX 2060 and
      // 4 GB GTX 1650 rows, and a card a whole class below. Datasets and floors are the discovery calls' values.
      runProbe(plainTempDir(t, "mom-card-class-"), "card_class", `#include <cstdint>
#include <cstdio>
#include "sycl/kawpow/admission.h"
#include "sycl/pow-intensity.h"
constexpr uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;
constexpr uint64_t meowpow = mom_kawpow::progpow_admission("meowpow").dataset_bytes;
static bool admits(uint64_t bytes, uint64_t dataset, uint64_t floor) { return pow_memory_admits({1, bytes, bytes}, false, dataset, floor); }
int main() {
  int failed = 0;
  failed += !admits(8589279232ULL, 1856 * MiB, 8 * GiB);    // zelhash, 8 GB RTX 3060 Ti
  failed += !admits(8163426304ULL, 3000 * MiB, 8 * GiB);    // actual RTX 2060 SUPER CUDA capacity
  failed += !admits(8187609088ULL, 3000 * MiB, 8 * GiB);    // CUDA reports 7808.3 MiB on an 8 GB RTX 4060 Ti
  failed += admits(8187609088ULL, 8960 * MiB, 6 * GiB);     // Octopus still needs its actual DAG and reserve
  failed += !admits(8370061312ULL, 3000 * MiB, 8 * GiB);    // beamhash3, 8 GB RTX 2070
  failed += !admits(6223495168ULL, 5 * GiB, 6 * GiB);       // evrprogpow, 6 GB RTX 2060
  failed += admits(8187609088ULL, meowpow, 6 * GiB);       // of an 8 GB RTX 4060 Ti and a 16 GB card,
  failed += !admits(15 * GiB + 512 * MiB, meowpow, 6 * GiB);  // only the 16 GB card holds MeowPoW's DAG
  failed += admits(6223495168ULL, 5888 * MiB, 6 * GiB);     // kawpow's 5.6-GiB DAG does not fit it
  failed += admits(8589279232ULL, 8960 * MiB, 6 * GiB);     // nor octopus's 8.5-GiB DAG an 8 GB card
  failed += !admits(12629049344ULL, 8960 * MiB, 6 * GiB);   // a 12 GB RTX 3060 holds it
  failed += !admits(4100980736ULL, 906 * MiB, 4 * GiB);     // zhash, 4 GB GTX 1650
  failed += pow_card_class_admits(4100980736ULL, 5 * GiB);   // nexapow's staged route: not a 4 GB card
  failed += !pow_card_class_admits(6223495168ULL, 5 * GiB);  // a 6 GB RTX 2060
  failed += admits(4100980736ULL, 4300 * MiB, 5 * GiB);     // etchash's DAG does not fit a 4 GB card
  failed += admits(7 * GiB + 512 * MiB, 1856 * MiB, 8 * GiB); // a class below
  failed += admits(6 * GiB, 5 * GiB + 512 * MiB + 1, 5 * GiB); // the dataset keeps its full headroom
  failed += pow_memory_admits({1, 16 * GiB, 4 * GiB}, false, 5 * GiB, 6 * GiB);  // conservative max_alloc
  failed += !pow_memory_admits({1, 16 * GiB, 4 * GiB}, true, 5 * GiB, 6 * GiB);  // trusted physical memory
  std::printf("%d\\n", failed);
  return failed;
}
`, { flags: [ "-std=c++17", ...cppWarnings, "-I", repoRoot ], ...hostCompile, timeout: 5000 });
    });

    test("PearlHash AMD discovery keeps the ordinary profile when capacity metadata throws", skipWindows, (t) => {
      const intensity = readSycl("intensity.inc");
      const capacityProbe = extractCppBlock(intensity, "  if (amd_pearlhash_native_shape(dev)) {");
      runProbe(plainTempDir(t, "mom-pearl-capacity-probe-"), "capacity_probe", [
        "#include <cstdio>",
        "struct Device {};",
        "struct Profile { unsigned m; };",
        "static bool amd_pearlhash_native_shape(const Device&) { return true; }",
        "static Profile pow_device_profile(const Device&) { throw 7; }",
        "static Profile pearlhash_amd_native_profile_for(const Profile&, bool) { return {524288}; }",
        "int main() {",
        "  Device dev;",
        "  Profile profile{131072};",
        capacityProbe,
        "  if (profile.m != 131072) return 1;",
        "  std::puts(\"PASS capacity fallback\");",
        "}",
        "",
      ], { stdout: "PASS capacity fallback\n" });
    });

    test("XelisHashV3 takes the measured per-SM batch by NVIDIA architecture and preserves overrides", linuxOnly, t => {
      const intensity = expandedSycl("intensity.inc");
      const internal = expandedSycl("lib-internal.h");
      const features = expandedSycl("nvidia-features.h");
      runProbe(tempDir(t, "mom-xelis-intensity-"), "selector",
        `#include "sycl/pow-intensity.h"
#include <cassert>
#include <string_view>
#define MOM_TEST_CUSTOM_DEVICE
#include "fault-harness.h"
#define MOM_SYCL_ADAPTIVECPP_CUDA
namespace sycl {
struct device {
  unsigned units = 34;
  int sm = 75;
  std::string_view name = "NVIDIA GeForce RTX 2060 SUPER";
  uint64_t capacity = 5888;
  template<class Info> auto get_info() const {
    if constexpr (std::is_same_v<Info, info::device::max_compute_units>) return units;
    else if constexpr (std::is_same_v<Info, info::device::name>) return name;
    else if constexpr (std::is_same_v<Info, info::device::global_mem_size>) return 8ULL << 30;
    else return capacity * 531 * 1024;
  }
};
}
namespace mom::nvidia {
int compute_capability(const sycl::device& device) { return device.sm; }
${extractCppBlock(features, "constexpr unsigned xelishashv3_nonces_per_sm(")}
}
static bool mom_has_usm_device(const sycl::device&) { return true; }
static bool mom_is_linux_alchemist(const sycl::device&) { return false; }
${extractCppBlock(internal, "inline bool mom_parse_env_ulong(")}
${extractBlocks(intensity, [ "static unsigned parse_pow_intensity_override(",
  "static uint64_t xelishashv3_scratch_capacity(", "static unsigned xelishashv3_intensity(" ])}
int main() {
  constexpr char override_name[] = "MOM_XELISHASHV3_INTENSITY";
  unsetenv(override_name);
  assert(xelishashv3_intensity({1}) == 128);
  assert(xelishashv3_intensity({2}) == 256);
  assert(xelishashv3_intensity({34}) == 4352);
  assert(xelishashv3_intensity({34, 75, "NVIDIA GeForce GTX 1660 SUPER"}) == 4352);  // by architecture, not model
  assert(xelishashv3_intensity({68, 75, "NVIDIA GeForce RTX 2080 Ti", 8448}) == 6319);  // memory still bounds it
  assert(xelishashv3_intensity({28, 61, "NVIDIA GeForce GTX 1080 Ti", 8448}) == 6144);  // unmeasured: automatic
  assert(xelishashv3_intensity({80, 70, "Tesla V100-SXM2-16GB", 12000}) == 5120);
  assert(xelishashv3_intensity({36, 120, "NVIDIA GeForce RTX 5060 Ti", 6000}) == 2304);
  assert(xelishashv3_intensity({28, 86, "NVIDIA GeForce RTX 3060", 8960}) == 6144);  // unmeasured: automatic
  assert(xelishashv3_intensity({34, 0}) == 5888);
  assert(setenv(override_name, "5888", 1) == 0);
  assert(xelishashv3_intensity({1}) == 5888);
  assert(xelishashv3_intensity({2}) == 5888);
  assert(xelishashv3_intensity({34}) == 5888);
  assert(xelishashv3_intensity({34, 75, "NVIDIA GeForce RTX 2060 SUPER", 4000}) == 4000);
}
`, { flags: [ "-std=c++20", "-O2", ...cppWarnings, "-I", repoRoot ], ...hostCompile, timeout: FIXTURE_RUN_TIMEOUT });
    });

    test("PearlHash calibrated NVIDIA profiles require a matching architecture and card class", skipWindows, (t) => {
      const intensity = readSycl("intensity.inc");
      const selector = extractBetween(
        intensity,
        "    if (sm == 75 && mom::nvidia::is_gtx_1660_ti_or_super(dev.get_info<sycl::info::device::name>()))",
        "    if (sm == 60",
      );
      runProbe(plainTempDir(t, "mom-pearl-nvidia-selector-"), "selector",
        `#include "sycl/nvidia-features.h"
#include "sycl/pow-intensity.h"
#define MOM_TEST_CUSTOM_DEVICE
#include "fault-harness.h"
namespace sycl {
struct device {
  std::string name;
  template<class T> std::string get_info() const { return name; }
};
}
using Profile = pearlhash_profile_t;
constexpr uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;
static void select_profile(int sm, const sycl::device& dev, uint64_t memory, Profile& profile) {
${extractBetween(intensity, "    const bool wide = memory", "\n#if")}
${extractBetween(intensity, "    if ((sm == 75 || sm == 89)", "\n#endif")}
${selector}
}
static bool same(const Profile& a, const Profile& b) {
  return a.m == b.m && a.n == b.n && a.k == b.k && a.rank == b.rank;
}
int main() {
  const Profile ordinary{65536, 65536, 4096, 256}, gtx1660_super{16384, 16384, 8192, 128};
  const struct { int sm; const char* name; Profile expected; uint64_t memory = 6 * GiB; } cases[] = {
    {75, "NVIDIA GeForce GTX 1660 SUPER", gtx1660_super},
    {75, "GeForce GTX 1660 SUPER", gtx1660_super},
    {74, "NVIDIA GeForce GTX 1660 SUPER", ordinary},
    {76, "NVIDIA GeForce GTX 1660 SUPER", ordinary},
    {75, "NVIDIA GeForce GTX 1660 Ti", gtx1660_super},
    {75, "GeForce GTX 1660 Ti", gtx1660_super},
    {75, "NVIDIA GeForce GTX 1660", ordinary},
    {75, "NVIDIA GeForce RTX 2060 SUPER", ordinary},
    {75, "NVIDIA GeForce RTX 2060 SUPER", {65536, 65536, 8192, 128}, 8163426304ULL},
    {75, "NVIDIA GeForce RTX 2060", ordinary},
    {89, "RTX 4060 Ti", {16384, 65536, 8192, 128}, 8187609088ULL},
    {89, "Ada", {16384, 65536, 8192, 128}, 8 * GiB - card_class_reserved},
    {89, "Ada", ordinary, 8 * GiB - card_class_reserved - 1},
    {89, "RTX 4060 Ti", {131072, 524288, 8192, 128}, 16 * GiB},
    {89, "smaller Ada", ordinary, 6 * GiB},
    {86, "Ampere", ordinary, 8187609088ULL},
    {120, "Blackwell", ordinary, 8187609088ULL},
  };
  for (const auto& test : cases) {
    Profile actual{};
    select_profile(test.sm, sycl::device{test.name}, test.memory, actual);
    if (!same(actual, test.expected)) { std::fprintf(stderr, "profile mismatch for SM%d %s\\n", test.sm, test.name); return 1; }
  }
}
`, { flags: [ ...cpp17.O2, "-I", repoRoot ], compiler: cxx });
    });

    test("integrated coverage fails unavailable devices and algorithms only when required", async (t) => {
      mockEnv(t, { MOM_REQUIRE_INTEGRATED_GPU_TESTS: "1" });

      const device = { dev: "gpu1", description: "Intel integrated test device", integrated: true };
      for (const required of [ true, false ]) {
        process.env["MOM_REQUIRE_INTEGRATED_GPU_TESTS"] = required ? "1" : "0";
        for (const [ devices, reason ] of [[[], /no devices/ ], [[ device ], /not available/ ]]) {
          const plan = await integratedPlan("octopus", devices, true);
          const cases = [ ...plan.values() ].flatMap((lane) => lane.serial);
          assert.equal(cases.length, 1);
          assert.equal(cases[0]?.required, required);
          assert.match(cases[0]?.reason || "", reason);
        }
      }
    });

    test("Pearl V3 policy matrix retains both SYCL fallback backends",
      async (t) => {
        const pearls = hashTests.filter(({ job }) => job.algo === "pearlhash");
        assert.equal(pearls.length, 3);
        assert.ok(pearls.every(({ job }) => job["pearlhash_cert_version"] === 3));
        t.mock.method(policyModule, "nvidiaComputeCapability", () => 120);
        const plan = new Map();
        await addDiscreteCases(plan, "pearlhash", [ "nvidia", "amd" ], async (algo, vendor) => {
          assert.equal(algo, "pearlhash");
          assert.ok(vendor === "nvidia" || vendor === "amd");
          return discreteDevice(algo, "gpu1", `${vendor} test GPU`);
        });
        assert.deepEqual([ ...plan.keys() ].sort(), [ "native", "sycl", "sycl-native" ]);
        const nvidia = policy.selection("pearlhash", "nvidia", process.platform, 120);
        assert.equal(nvidia.backend, "native");
        assert.ok(nvidia.pearlhashProfile);
        assertFields(nvidia.pearlhashProfile, { k: 8192, rank: 128 });
        assert.equal(policyModule.selection("pearlhash", "amd", process.platform)?.backend, "native");

        for (const [ laneBackend, lane ] of plan) {
          assert.equal(lane.discrete.length, 2, laneBackend);
          for (const testCase of lane.discrete) {
            assert.deepEqual(testCase.definitions, pearls);
            const select = testCase.select;
            assert.ok(select);
            for (const pearl of pearls) {
              const selected = select(pearl);
              assert.equal(selected.job["backend"], laneBackend);
              assert.equal(selected.job["pearlhash_cert_version"], pearl.job["pearlhash_cert_version"]);
              assert.equal(selected.env?.["MOM_GPU_BACKEND"], testCase.name.startsWith("nvidia ") ? "nvidia" : "amd");
            }
          }
        }
        assert.ok(plan.get("sycl")?.discrete.every(({ name }) => name.includes("(sycl fallback)")));
        assert.ok(plan.get("sycl-native")?.discrete.every(({ name }) => name.includes("(sycl-native fallback)")));
      });
  });

  test.describe("Incremental builds, hardware capabilities, and portable GPU kernels", { concurrency: false }, () => {
    test("Windows DPC++ keeps PearlHash V4 out of the ordinary CUDA device link", () => {
      const { dpcppSm120aArgs, dpcppCudaPtxFlags } = require("../scripts/native-gpu-build");
      const worker = readRepo("scripts/build-sycl-cuda-win.ps1");
      assert.equal(policy.selection("pearlhash", "nvidia", "win32", 120).key, "dpcpp");
      assert.match(worker, /\$withV4 = \$false\s+if \(\$withCuda\) \{[\s\S]*\$withV4 = .* -ge 12080/);
      const main = extractBetween(worker, "foreach ($entry in $main.GetEnumerator())", "if ($withV4) {");
      assert.ok(main.includes("if ($withV4 -and $s -eq 'pearlhash') { $sourceArgs += '-DMOM_PEARLHASH_HAS_V4' }"));
      assert.ok(main.includes("$F + $sourceArgs +"));
      assert.equal(worker.match(/-DMOM_PEARLHASH_HAS_V4/g)?.length, 1);
      const compile = extractBetween(worker, "if ($withV4) {", "# PearlHash ESIMD");
      const flags = extractBetween(compile, "$v4Args = @(", ")");
      assert.deepEqual(Array.from(flags.matchAll(/['"]([^'"]+)['"]/g), m => m[1]),
        dpcppSm120aArgs([ "-fsycl", "-fsycl-targets=spir64,nvidia_gpu_sm_80", ...dpcppCudaPtxFlags, "--cuda-path=$CudaPath" ]));
      assert.match(compile, /New-ClangTask \$clang \(\$v4Args \+ \$F \+\s+@\('-c','sycl\\pearlhash\\v4-search\.cpp','-o',\$v4Bundle\)/);
      const link = extractBetween(worker, "Invoke-ClangTasks $compileTasks $buildJobs", "# Link the unified");
      assert.doesNotMatch(compile + link, /\$cudaPtxArgs|\+ptx85/);
      assert.match(link, /if \(\$withV4\) \{[\s\S]*\$v4LinkArgs = \$v4Args \+ .*'-fsycl-link',\$v4Bundle,'-o',\$v4Image/);
      assert.match(link, /Invoke-MomIncrementalLink \$clang \$v4LinkArgs @\(\$v4Bundle\) \$v4Image/);
      assert.match(link, /Invoke-MomIncrementalLink \$bundler .*'-unbundle'.*'-targets=host-x86_64-pc-windows-msvc'/);
      assert.match(link, /"-input=\$v4Bundle","-output=\$v4Host"\) @\(\$v4Bundle\) \$v4Host/);
      assert.ok(link.includes("$objs += $v4Host, $v4Image"));
      assert.doesNotMatch(worker, /\$objs \+= .*?\$v4Bundle|nvidia_gpu_sm_120a/);
      assert.ok(worker.includes("Remove-MomObsoleteCompileOutputs $obj ($objs + $compileTasks.Object)"));
    });

    test("Windows DPC++ gates PearlHash V4 on the selected CUDA header", { skip: process.platform !== "win32" }, t => {
      const worker = readRepo("scripts/build-sycl-cuda-win.ps1");
      const gate = extractBetween(worker, "$cudaHeader = Join-Path", "if (-not $withV4)");
      const sdk = tempDir(t, "mom cuda sdk ");
      fs.mkdirSync(path.join(sdk, "include"));
      const script = path.join(sdk, "gate.ps1");
      fs.writeFileSync(script, "$ErrorActionPreference = 'Stop'\n$CudaPath = $PSScriptRoot\n" + gate + "\nWrite-Output $withV4\n");
      for (const version of [ 12060, 12080, 12090, 13000, 0 ]) {
        fs.writeFileSync(path.join(sdk, "include/cuda.h"), version ? "#define CUDA_VERSION " + version + "\r\n" : "");
        const result = spawnSync("powershell.exe", [ "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script ],
          { encoding: "utf8", timeout: 10000, windowsHide: true });
        assert.equal(result.status, version ? 0 : 1, result.stdout + result.stderr);
        if (version) { assert.equal(result.stdout.trim(), version >= 12080 ? "True" : "False"); }
      }
    });

    plainDirectoryTest("Linux AdaptiveCpp rejects a symlinked build root before cleanup", "mom-adaptive-root-test-", skipWindows, (temp, t) => {
      const external = plainTempDir(t, "mom-adaptive-external-test-");
      fs.mkdirSync(path.join(temp, "scripts"));
      for (const file of [ "adaptivecpp-entrypoint.sh", "build-helpers.sh", "build-environment.js" ]) {
        fs.copyFileSync(path.join(repoRoot, "scripts", file), path.join(temp, "scripts", file));
      }
      fs.writeFileSync(path.join(temp, "scripts/cxx-adaptivecpp.sh"), "#!/bin/sh\nexit 0\n");
      fs.symlinkSync(external, path.join(temp, "build"), "dir");
      const result = spawnSync("bash", [ "scripts/adaptivecpp-entrypoint.sh", "true" ], {
        cwd: temp,
        encoding: "utf8",
        env: { ...process.env, MOM_ADAPTIVE_BUILD_DIR: "build/cache/acpp-hip" },
      });
      assert.equal(result.status, 2, result.stdout + result.stderr);
      assert.match(result.stderr, /build root must not be a symbolic link/);
      assert.deepEqual(fs.readdirSync(external), []);
    });

    test("Linux source receipts hash the combined compiler wrapper", () => {
      const { sourceInputs, fileHash } = require("../scripts/build-source-inputs");
      assert.equal(sourceInputs(repoRoot).graph["scripts/cxx-combined.sh"],
        fileHash(path.join(repoRoot, "scripts/cxx-combined.sh")));
    });

    testValue("Windows Intel NexaPoW uses oneAPI after the cold-JIT fix",
      assert.equal, () => policy.selection("nexapow", "intel", "win32").key, "oneapi");

    cppTest("asynchronous Xelis and Zel retain events without adding waits", (t) => {
      let search = readSycl("xelishashv3/search.inc");
      // Omit only GPU kernel bodies: preserve the real stage helper, dispatch, owner scopes and waits.
      const submissions = [ ...search.matchAll(/^([ \t]*return s\.queue\.submit\(\[&\]\(sycl::handler& h\) \{)/gm) ];
      assert.equal(submissions.length, 4);
      for (let i = submissions.length - 1; i >= 0; --i) {
        const match = submissions[i];
        assert.ok(match && match.index !== undefined && match[1]);
        const block = extractCppBlock(search.slice(match.index), match[1]);
        const end = match.index + block.length - 1;
        assert.equal(search.slice(end, end + 2), ");");
        search = search.slice(0, match.index) + "    return s.queue.submit();" + search.slice(end + 2);
      }
      // The rounds hand round 1 its parent tags: take the production type with them.
      const rounds = extractCppBlock(readSycl("zelhash/rounds.inc"), "struct ParentTags {") + ";\n" +
        extractCppBlock(readSycl("zelhash/proof.inc"), "static std::array<sycl::event, 4> run_collision_rounds(");
      const entry = readSycl("zelhash/zelhash.cpp");
      const begin = entry.indexOf("#if defined(MOM_SYCL_HAS_CUDA)", entry.indexOf("uint64_t t_round[4]"));
      const end = entry.indexOf("  const uint64_t t_rounds_end", begin);
      assert.ok(begin >= 0 && end > begin);
      const call = entry.slice(begin, end);
      assert.equal((call.match(/const auto round_events/g) || []).length, 3);
      // Compile-only ownership coverage: this CPU fixture does not qualify a GPU or identify an
      // AMD root cause. HIP keeps the existing portable/nonportable pair; CUDA exercises both
      // compact dispatches, and the Intel-only branch exercises the generic dispatch.
      const variants = [
        { name: "hip", defines: [ "-DMOM_SYCL_HAS_HIP" ], compacts: [ true ], portable: [ false, true ]},
        { name: "cuda", defines: [ "-DMOM_SYCL_HAS_CUDA" ], compacts: [ true, false ], portable: [ false ]},
        { name: "intel", defines: [], compacts: [ false ], portable: [ false ]},
      ];
      const { fixture, source } = cppFixture(t, "mom-async-events-", "async-event-lifetime.cpp", "events", "fixture.cpp");
      for (const candidate of [ false, true ]) {
        // Negative control removes ONLY retention. A pending-handle mock is an ownership test,
        // not proof that the actual AMD driver stall was caused by its modeled pool behavior.
        writeFiles(fixture, {
          "xelis-search.inc": candidate ? search : search.replace("      return event;\n", "")
            .replace(/\[\[maybe_unused\]\] const auto stage[13]_event =\s*/g, ""),
          "zel-rounds.inc": candidate ? rounds : rounds.replace("static std::array<sycl::event, 4>", "static void")
            .replace("  return {r0, r1, r2, r3};\n", ""),
          "zel-call.inc": candidate ? call : call.replace(/\[\[maybe_unused\]\] const auto round_events =\s*/g, ""),
        });
        for (const variant of variants) {
          for (const portable of variant.portable) {
            const executable = path.join(fixture, `events-${variant.name}-${Number(portable)}`);
            compileCpp(executable, [ "-std=c++20", "-O0", ...cppWarnings,
              "-Wno-unused-variable", "-Wno-unused-parameter", "-D_WIN32", "-DMOM_XELISHASHV3_ESIMD",
              ...variant.defines, "-DCANDIDATE=" + Number(candidate),
              ...(portable ? [ "-DMOM_SYCL_PORTABLE_OPENCL" ] : []), source ]);
            for (const compact of variant.compacts) {
              // Cover dedicated native ordering and ACPP's conditional strong
              // previous_submission owner, replaced only after the new record.
              for (const emulated of [ false, true ]) {
                const hazardous = candidate ? 0 : portable ? 1 : 3;
                expectRun(executable, [ Number(compact), Number(emulated) ], {
                  status: candidate ? 0 : 17,
                  stdout: `ASYNC_EVENT_LIFETIME candidate=${Number(candidate)} portable=${Number(portable)} emulated=${Number(emulated)} cases=8 hazardous=${hazardous}\n`,
                });
              }
            }
          }
        }
      }
    });

    cppTest("Pearl CUDA checkpoint ternary logic preserves every accumulator word", (t) => {
      const kernel = readSycl("pearlhash/cuda-kernel.inc");
      const helper = extractCppBlock(kernel, "__device__ __forceinline__ uint32_t pearlhash_xor3(");
      const assembly = /asm volatile\("lop3\.b32 %0, %1, %2, %3, (0x[0-9a-f]+);"\s*: "=r"\(out\) : "r"\(a\), "r"\(b\), "r"\(c\)\);/;
      const match = helper.match(assembly);
      assert.ok(match, "the actual PTX operand mapping must match the emulated truth table");
      // The first checkpoint tile reduction: eight accumulator words folded into one part.
      const reduction = /const uint32_t v0 = uint32_t\(accumulator\(lo\)\);[\s\S]*?uint32_t part = [^;]+;/.exec(kernel);
      assert.ok(reduction);
      const { fixture, source, executable } = cppFixture(
        t, "mom-cuda-checkpoint-xor-", "pearlhash-cuda-reduction.cpp", "probe", "reduction.cpp");
      writeFiles(fixture, { "reduction.inc": reduction[0] + "\n" });
      for (const negative of [ false, true ]) {
        const truth = Number(match[1]) ^ Number(negative);
        writeFiles(fixture, { "xor3.inc": helper.replace(assembly, `out = fixture_lop3(a, b, c, ${truth}u);`) });
        compileCpp(executable, [ ...cpp17.O2, source ]);
        checkControl(executable, [], negative, /^PASS actual-source CUDA checkpoint/,
          /differs from the canonical reduction/, 5000);
      }
    });

    cppTest("Xelis cleanup attempts every allocation and preserves replacement ownership", (t) => {
      const state = readSycl("xelishashv3/state.inc"), internal = readSycl("lib-internal.h");
      const { fixture, source, executable } = cppFixture(
        t, "mom-xelis-ownership-", "xelishashv3-ownership.cpp", "fixture", "fixture.cpp");
      writeFiles(fixture, {
        "ownership.inc": extractBlocks(state, [ "  ~State()", "  void ensure(unsigned count)" ]),
        "usm.inc": extractCppBlock(internal, "class UsmPtr {") + ";\n" +
          extractCppBlock(internal, "UsmPtr<T> mom_usm_alloc("),
      });
      runCpp(executable, [ ...cpp17.O2, source ], { stdout: "PASS XelisHashV3 ownership cleanup and growth\n" });
    });

    cppTest("Zel and Beam reserve solver diagnostics for tests or explicit profiling", (t) => {
      const { fixture, source } = cppFixture(t, "mom-solver-diagnostics-", "solver-diagnostics.cpp", "probe", "fixture.cpp");
      writeEnvFlagParser(fixture);
      writeTransferGuard(fixture, readSycl("lib-internal.h"));
      const parts = [ "zelhash", "beamhash3" ].map((algo) => {
        const text = readSycl(`${algo}/${algo}.cpp`);
        const prof = text.match(/static const bool prof = [^;]+;/)?.[0];
        const log = text.match(/const bool log = [^;]+;/)?.[0];
        const arena = text.match(/state\.ensure_arenas\([^;]+;/)?.[0];
        assert.ok(prof && log && arena);
        assert.ok(prof.includes(algo === "zelhash" ? "MOM_ZELHASH_PROF" : "MOM_BEAMHASH3_PROF"));
        const start = algo === "zelhash"
          ? text.indexOf("if (log) {", text.indexOf("uint32_t cand_count"))
          : text.lastIndexOf("if (log) {");
        assert.ok(start >= 0);
        // Replace reporting calls only: retain the actual guard, copy size, counter walk and wait.
        const diagnostic = extractCppBlock(text.slice(start), "if (log) {")
          .replaceAll("std::fprintf", "report").replaceAll("std::fflush", "flush");
        return { prefix: algo === "zelhash" ? "zel" : "beam", prof, log, arena, diagnostic };
      });
      for (const legacy of [ true, false ]) {
        for (const part of parts) {
          const log = legacy ? "const bool log = !is_benchmark;" : part.log;
          const arena = legacy ? "state.ensure_arenas(!is_benchmark);" : part.arena;
          writeFiles(fixture, {
            [part.prefix + "-setup.inc"]: `${part.prof}\n${log}\n${arena}`,
            [part.prefix + "-diagnostic.inc"]: part.diagnostic,
          });
        }
        const executable = path.join(fixture, legacy ? "legacy" : "candidate");
        compileCpp(executable, [ "-std=c++17", "-O0", source ]);
        for (const part of parts) {
          for (const mode of legacy ? [ 0 ] : [ 0, 1, 2 ]) {
            for (const prof of legacy ? [ 0 ] : [ 0, 1 ]) {
              // mom_env_flag: "0" is off like an unset variable; "1" turns profiling on.
              const env = { ...process.env, MOM_ZELHASH_PROF: String(prof), MOM_BEAMHASH3_PROF: String(prof) };
              expectRun(executable, [ mode, prof, part.prefix ], {
                env, status: legacy ? (part.prefix === "zel" ? 17 : 18) : 0,
                stdout: legacy ? undefined : "PASS actual-source solver diagnostic gates\n",
                stderr: legacy ? (part.prefix === "zel"
                  ? "FAIL Zel diagnostic mode=0 prof=0 copies=1 waits=1\n"
                  : "FAIL Beam diagnostic mode=0 prof=0 reports=1\n") : undefined,
              });
            }
          }
        }
      }
    });

    cppTest("BeamHash3 counts nonqualifying M4 proofs but never submits them through the retired override", t => {
      const vector = hashTests.find(({ name }) => name.includes("M4 keystone solve"));
      assert.ok(vector && typeof vector.expected === "string" && vector.job.blob_hex);
      const bytes = Buffer.from(vector.expected, "hex");
      assert.equal(bytes[0], 3);
      const fixture = tempDir(t, "mom-beam-proofs-");
      const beam = expandedSycl("beamhash3/beamhash3.cpp");
      writeEnvFlagParser(fixture);
      runProbe(fixture, "proofs", `
#include <cassert>
#include <cstdlib>
#include <optional>
#include "equihash-pow.h"
#include "mom_env_flag.inc"
constexpr unsigned NUM_LEAVES = 32, INDEX_BITS = 25, PREWORK_BYTES = 32, NONCE_BYTES = 8;
${extractCppBlock(beam, "struct BeamCandidate {")};
${extractBlocks(beam, [ "static void compress_indices(", "static bool beam_target_reached(" ])}
int main() {
  const uint8_t input[] = {${Buffer.from(vector.job.blob_hex, "hex").join(",")}};
  const uint8_t expected[] = {${bytes.subarray(0, 1 + 3 * 104).join(",")}};
  uint8_t difficulty[32]{}, solution_out[SMALL_BLOB_SOL_LEN]{};
  auto* target = difficulty;
  std::vector<BeamCandidate> cand_h(3);
  for (unsigned i = 0; i < 3; ++i) {
    const auto* proof = expected + 1 + i * 104;
    for (unsigned bit = 0; bit < 800; ++bit)
      cand_h[i].leaves[bit / 25] |= ((proof[bit / 8] >> (bit % 8)) & 1u) << (bit % 25);
  }
  std::reverse(cand_h.begin(), cand_h.end());
  cand_h.push_back(cand_h.front());
  cand_h.push_back({}); // repeated leaves
  const auto run = [&](bool is_test, bool is_benchmark) {
    [[maybe_unused]] const size_t cand_count = cand_h.size();
    size_t distinct_count = 0;
    int n_solutions = 0;
${extractBetween(beam, "    const uint8_t* extranonce = input +", "    if (log) {")}
    assert(distinct_count == 3 && n_solutions == solution_out[0]);
  };
  target[28] = 128; // valid packed difficulty, well above all three proofs
  run(false, false);
  for (uint8_t byte : solution_out) assert(byte == 0);
  run(true, false);
  assert(!std::memcmp(solution_out, expected, sizeof(expected)));
  run(false, true);
  assert(solution_out[0] == 3);
  target[28] = 0;
  run(false, false);
  assert(solution_out[0] == 3);
}
`, { flags: [ "-std=c++17", "-O2", ...cppWarnings, "-I", syclRoot ],
        env: { ...process.env, MOM_BEAMHASH3_FORCE_SUBMIT: "1" }});
    });

    cppTest("BeamHash3 profiles its single test solve without changing steady mining profiling", t => {
      const expression = readSycl("beamhash3/beamhash3.cpp").match(/const bool compact_profile = ([^;\n]+);/)?.[1];
      assert.ok(expression, "exercise the actual compact profile selector");
      runProbe(plainTempDir(t, "mom-beam-profile-selector-"), "profile",
        `bool profile(bool prof, bool is_test, unsigned& compact_profile_call) { return ${expression}; }
int main() {
  unsigned test_calls = 0, mining_calls = 0, disabled_calls = 0;
  if (!profile(true, true, test_calls) || profile(true, true, test_calls) || profile(true, true, test_calls)) return 1;
  if (profile(true, false, mining_calls) || !profile(true, false, mining_calls) || profile(true, false, mining_calls)) return 2;
  if (profile(false, true, disabled_calls) || profile(false, false, disabled_calls) || disabled_calls != 0) return 3;
  return 0;
}\n`, debugProbe);
    });

    cppTest("BeamHash3 kernel-limit queries stay profiling-only and select the actual round-one specialization", t => {
      const block = extractCppBlock(readSycl("beamhash3/beamhash3.cpp"),
        "      if (compact_profile && sycl_is_level_zero_gpu(state.device))");
      runProbe(plainTempDir(t, "mom-beam-kernel-limit-"), "query",
        `unsigned calls, contexts, observed_wg, observed_round; bool observed_pair, observed_type, observed_bmg;
template <unsigned R, bool Pair> struct BeamCompactRoundKernel { static constexpr unsigned round = R; static constexpr bool paired = Pair, bmg = false; };
template <unsigned R> struct BeamCompactBmgRoundKernel { static constexpr unsigned round = R; static constexpr bool paired = true, bmg = true; };
struct Queue { int get_context() { ++contexts; return 0; } };
struct State { Queue queue; bool device; };
bool sycl_is_level_zero_gpu(bool device) { return device; }
template <class K> void beamhash3_log_kernel_limit(int, bool, bool paired, unsigned wg) {
  ++calls; observed_pair = paired; observed_type = K::paired; observed_bmg = K::bmg; observed_round = K::round; observed_wg = wg;
}
void candidate(bool compact_profile, bool level_zero, bool compact_pair_partitions, bool bmg_layout) {
  State state{{}, level_zero}; unsigned compact_pair_round1_wg = 640, compact_round_wg = 768;
  ${block}
}
int main() {
  for (unsigned prof = 0; prof < 2; ++prof) for (unsigned l0 = 0; l0 < 2; ++l0)
    for (unsigned paired = 0; paired < 2; ++paired) for (unsigned bmg = 0; bmg <= paired; ++bmg) {
      calls = contexts = 0; candidate(prof, l0, paired, bmg);
      if (calls != (prof && l0) || contexts != calls) return 1;
      if (calls && (observed_round != 1 || observed_pair != bool(paired) || observed_type != bool(paired) ||
          observed_bmg != bool(bmg) || observed_wg != (paired ? 640u : 768u))) return 2;
    }
  return 0;
}\n`, debugProbe);
    });

    cppTest("Octopus cooperative polynomial batches preserve every point and ordered FNV", async (t) => {
      const source = readSycl("octopus/device.inc");
      const cooperative = extractCppBlock(source, "inline void octopus_hash_cooperative(");
      // Several constants may share one declaration statement, so each statement is copied once.
      const constants = [ ...new Set([ "MOD", "POLYNOMIAL_SIZE", "POLYNOMIAL_LANES", "POLYNOMIAL_BATCH", "FNV_PRIME" ].map(name => {
        const declaration = source.match(new RegExp("^constexpr uint32_t (?:[^;]*?,\\s*)?" + name + " = [^;]+;", "m"));
        assert.ok(declaration, name);
        return declaration[0];
      })) ];
      const fixture = plainTempDir(t, "mom-octopus-polynomial-");
      writeFiles(fixture, {
        "field.inc": constants.join("\n") + "\n" +
          extractBlocks(source, [ "inline uint64_t fnv64(", "inline uint32_t mod_field(", "inline uint32_t mad_field(" ], "\n"),
        "polynomial.inc": extractBetween(cooperative, "#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)",
          "  uint32_t seed[CACHE_NODE_WORDS];"),
      });
      for (const [ name, defines ] of Object.entries({
        ordinary: [], "acpp-cuda": [ "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_ADAPTIVECPP_CUDA" ],
        "acpp-hip": [ "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_HAS_HIP" ],
        portable: [ "MOM_SYCL_PORTABLE_OPENCL" ],
      })) {
        await t.test(name, () => runCpp(path.join(fixture, name), [
          ...cpp17.O2, "-UNDEBUG", ...defines.map(v => "-D" + v), "-I" + fixture, native("octopus-polynomial.cpp"),
        ], { compileTimeout: 60000, timeout: 10000,
          stdout: "Octopus polynomial: 512 lanes / 16384 points and ordered FNV passed\n" }));
      }
    });

    cppTest("Octopus Toom-3 planes decode every field value and fold exactly", (t) => {
      const device = readSycl("octopus/device.inc"), matrix = readSycl("octopus/matrix-search.inc");
      const hip = readSycl("octopus/amd-walk.hip.inc").replace(/^R"HIP\(\n|\)HIP"\n$/g, "");
      const modulus = device.match(/^constexpr uint32_t MOD = [^;]+;/m);
      assert.ok(modulus);
      const fixture = tempDir(t, "mom-octopus-toom-");
      writeFiles(fixture, {
        "field.inc": modulus[0] + "\n",
        "toom.inc": extractBetween(matrix, "constexpr unsigned NativeToomProducts = 5;",
          "#if defined(OCTOPUS_ESIMD)\nconstexpr unsigned NativeModBits"),
        "gfx11.inc": "namespace gfx11 {\nusing u32 = uint32_t;\n" +
          "#define OCTOPUS_TOOM 1\n#define __device__\n#define __forceinline__ inline\n" +
          extractBetween(hip, "constexpr u32 MOD =", "struct Hits") +
          extractBlocks(hip, [ "int toom_plane(", "void split_toom(", "int fold_carry(" ].map(d => "__device__ __forceinline__ " + d)) +
          "#undef OCTOPUS_TOOM\n#undef __device__\n#undef __forceinline__\n}\n",
      });
      runCpp(path.join(fixture, "toom"), [ "-std=c++17", "-O2", "-ffp-contract=off", ...cppWarnings, "-pedantic",
        "-Wno-unknown-pragmas", "-I" + fixture, native("octopus-toom-planes.cpp") ], {
        compileTimeout: 60000, timeout: FIXTURE_RUN_TIMEOUT,
        stdout: "Octopus Toom planes and gfx11 carry: 1032193 values exact\n",
      });
    });

    cppTest("Xelis, HooHash, ESIMD and portable wide products retain exact limb carries", async (t) => {
      const shared = readSycl("lib-internal.h"), xelis = readSycl("xelishashv3/device.inc");
      const directory = tempDir(t, "mom-wide-multiply-");
      writeFiles(directory, {
        "wide-multiply.inc": extractBlocks(shared, [ "inline uint64_t mom_mul_wide_u32(", "inline uint64_t mom_mul_hi_u64(" ]) +
          "inline uint64_t mul_wide32(uint32_t a, uint32_t b) { return mom_mul_wide_u32(a,b); }\n" +
          extractCppBlock(xelis, "inline uint64_t mul_hi64_portable("),
      });
      for (const defines of [[], [ "MOM_SYCL_PORTABLE_OPENCL" ], [ "MOM_SYCL_ADAPTIVECPP" ], [ "MOM_XELISHASHV3_ESIMD" ],
        [ "MOM_XELISHASHV3_ESIMD", "__INTEL_LLVM_COMPILER=20260000" ]]) {
        const name = defines.join("+") || "ordinary";
        await t.test(name, () => runCpp(path.join(directory, name), [ "-std=c++17", "-O3", ...cppWarnings, "-UNDEBUG",
          ...defines.map(define => "-D" + define), "-I", directory, native("wide-multiply.cpp") ],
        { compileTimeout: 30000, timeout: 10000 }));
      }
    });

  });

  test.describe("Equihash geometry, cache policy, and compiler scoping", { concurrency: false }, () => {
    directoryTest("BeamHash3 portable worker cannot select uncompiled compact arenas", "mom-beam-compact-portable-", skipNoCxx, (fixture) => {
      writeEnvFlagParser(fixture);
      // The non-portable control proves the fixture can observe compact selection at all.
      for (const [ portable, expected ] of [[ true, 0 ], [ false, 9 ]]) {
        runCpp(path.join(fixture, portable ? "portable" : "native"), [ ...cpp17.O2,
          ...(portable ? [ "-DMOM_SYCL_PORTABLE_OPENCL" ] : []), "-I", fixture,
          native("beamhash3-compact-portable.cpp") ],
        { stdout: `beam compact enabled=${expected}\n` });
      }
    });

    test("BeamHash3 fine-bucket arenas are admitted on free memory in 64-bit arithmetic", {
      skip: process.platform === "win32" ? "requires a POSIX host C++ compiler" : false,
    }, (t) => {
      // The real geometry: device.inc's parameters, layout.inc's compact constants (CUDA build) and its fine section.
      const device = readSycl("beamhash3/device.inc"), layout = readSycl("beamhash3/layout.inc");
      const params = device.slice(0, device.indexOf("// blob layout"));
      const compact = layout.slice(0, layout.indexOf("// Keep arena selection consistent"))
        .replace(/^using \w+_atomic_u32 = [^;]+;/gm, "");
      const fineStart = layout.indexOf("// ---- Fine-bucket compact layout"),
        fineEnd = layout.indexOf("constexpr bool beam_fine_memory_admits(");
      assert.ok(fineStart > 0 && fineEnd > fineStart);
      const fine = layout.slice(fineStart, layout.indexOf("\n", fineEnd) + 1);
      runProbe(tempDir(t, "mom-beam-fine-admission-"), "fine", `#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
${params}
${compact}
${fine}
constexpr uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
// Two arenas of 65536 x 640 64-byte rows and 65536 counters: 5.0 GiB, past 2^32; then 512 MiB of headroom.
static_assert(FINE_ROWS == 41943040 && FINE_ARENA_BYTES == 5 * GiB + 512 * 1024 && FINE_ARENA_BYTES > UINT32_MAX);
static_assert(FINE_FREE_BYTES == FINE_ARENA_BYTES + 512 * MiB);
static_assert(COMPACT_MAX_ROWS == 8192 * 4480 && FINE_ROWS > COMPACT_MAX_ROWS);
static_assert(FINE_ROUND_LOCAL_BYTES == 47364);
int main() {
  int failed = 0;
  failed += fine_pos(FINE_NBUCKETS - 1, FINE_NSLOTS - 1) != FINE_ROWS - 1; // the last row, in 32 bits
  failed += !beam_fine_memory_admits(FINE_FREE_BYTES);
  failed += beam_fine_memory_admits(FINE_FREE_BYTES - 1);
  failed += beam_fine_memory_admits(0);                           // unknown free memory
  failed += !beam_fine_memory_admits(7 * GiB + 900 * MiB);        // an idle 8 GB card
  failed += beam_fine_memory_admits(5 * GiB + 400 * MiB);         // an 8 GB card with 2.6 GiB in use
  failed += beam_fine_memory_admits(uint32_t(FINE_FREE_BYTES));   // the sum truncated to 32 bits
  std::printf("%d\\n", failed);
  return failed;
}
`, { flags: [ "-std=c++17", ...cppWarnings, "-Wno-unknown-pragmas", "-DMOM_SYCL_ADAPTIVECPP_CUDA" ],
        ...hostCompile, timeout: 5000 });
    });

    test("Combined compiler wrapper fails closed on missing targets or an AOT device without spir64_gen", {
      skip: process.platform === "win32",
    }, () => {
      const env = { ...process.env };
      for (const name of [ "npm_package_json", "MOM_COMBINED_TARGETS", "MOM_INTEL_AOT_DEVICE" ]) { delete env[name]; }
      const wrapper = path.join(repoRoot, "scripts/cxx-combined.sh");
      const unset = spawnSync("bash", [ wrapper, "-c", "probe.cpp" ], { encoding: "utf8", env });
      assert.notEqual(unset.status, 0);
      assert.match(unset.stderr, /MOM_COMBINED_TARGETS must be set by combined-build\.sh/);
      const withoutGen = spawnSync("bash", [ wrapper, "-c", "probe.cpp" ], { encoding: "utf8",
        env: { ...env, MOM_COMBINED_TARGETS: "spir64,nvidia_gpu_sm_80", MOM_INTEL_AOT_DEVICE: "bmg-g21" }});
      assert.equal(withoutGen.status, 2, withoutGen.stderr);
      assert.match(withoutGen.stderr, /MOM_INTEL_AOT_DEVICE requires spir64_gen in MOM_COMBINED_TARGETS/);
    });

  });

  test.describe("NexaPoW and DAG dispatch tuning", { concurrency: false }, () => {
    testCases([
      [ "NexaPoW vectors keep the bounded staged-test timeout", 25,
        () => hashTests.find(({ job }) => job.algo === "nexapow") ],
      [ "Nexa performance tests retain their extended timeout", 15,
        () => perfTests.find(({ algo }) => algo === "nexapow") ],
    ], (_t, minutes, findVector) => {
      const vector = findVector();
      assert.ok(vector);
      assert.equal(vector.timeoutMs, minutes * 60 * 1000);
    });

    cppTest("Ethash DAG chunks retire each dispatch and honor overrides before device defaults", (t) => {
      const kawpow = readSycl("kawpow/state.inc"), ethashDag = readSycl("ethash-dag.inc"), library = readSycl("lib-internal.h");
      const fixture = plainTempDir(t, "mom-ethash-dag-chunks-");
      writeFiles(fixture, {
        "unsigned-env.inc": extractBlocks(library, [ "inline bool mom_parse_env_ulong(", "inline bool mom_parse_env_u32(" ], "\n"),
        "round-up-size.inc": extractCppBlock(library, "inline size_t mom_round_up_size("),
        "ethash_dag_chunk.inc": extractCppBlock(ethashDag, "inline uint32_t ethash_dag_chunk_nodes("),
        "kawpow_dag_chunk.inc": extractCppBlock(kawpow, "  static uint32_t kawpow_dag_chunk_nodes("),
      });
      for (const windows of [ false, true ]) {
        runCpp(path.join(fixture, windows ? "windows" : "linux"), [ ...cpp17.O2, "-Wno-unknown-pragmas",
          ...(windows ? [ "-DMOM_FIXTURE_WINDOWS" ] : []), "-I", fixture, "-I", repoRoot,
          native("ethash-dag-chunks.cpp") ],
        { env: {}, stdout: "PASS Ethash DAG chunk retirement and override policy\n" });
      }
    });
  });

  async function tuneCnGpu(rates) {
    const opt = {
      algo_params: { "cn/gpu": { backend: "auto", dev: "gpu1*[intensity=1536]", perf: null, tuning: {}}},
      bench_algo_params: 0, default_msrs: {}, gpu_tune: 0,
      job: { algo: null, backend: "auto", blob_hex: "", dev: "", height: 0, seed_hex: "" },
      log_level: 0, pool_ids: { active: 0, primary: 0, donate: null },
      pool_time: {
        close_wait: 0, connect_throttle: 0, donate_interval: 0, donate_length: 0,
        first_job_wait: 0, keepalive: 0, primary_reconnect: 0, stats: 0,
      },
      pools: [], save_config: "",
    };
    const fakeHelper = {
      formatHashrate: String,
      log: () => undefined,
      log_err: (message) => assert.fail(message),
      repeat: (fn) => { fn(() => fakeHelper.repeat(fn)); },
    };
    const tuner = require("../miner/gpu-autotune")({
      h: fakeHelper,
      opt,
      gpuTuning,
      benchAlgo: (_algo, callback, dev) => {
        const rate = rates.get(dev);
        if (rate === undefined) { throw new Error(`Missing tuning rate for ${dev}`); }
        callback(rate);
      },
    });
    await new Promise((resolve) => tuner.tuneAlgo("cn/gpu", () => resolve(undefined)));
    const algoParams = opt.algo_params["cn/gpu"];
    if (!algoParams) { throw new Error("cn/gpu tuning parameters disappeared"); }
    return algoParams.dev;
  }

  test.describe("GPU discovery and backend annotations", { concurrency: false }, () => {
    test("GPU test discovery excludes integrated devices", () => {
    // Device names are deliberately arbitrary: discovery uses only SYCL's integrated marker, never
    // a model-name/PCI-ID list, so new and unlisted GPU generations are covered automatically.
      const output = [
        "gpu1: Unlisted Intel discrete accelerator via Level Zero",
        "gpu2: Unlisted Intel integrated accelerator via Level Zero [integrated]",
      ].join("\n");
      assert.deepEqual(parseDiscreteGpuDevices(output), [{
        dev: "gpu1", description: "Unlisted Intel discrete accelerator via Level Zero",
      }]);

      assert.deepEqual(parseDiscreteGpuDevices([
        "gpu1: Future AMD discrete accelerator via HIP",
        "gpu2: Future AMD integrated accelerator via HIP [integrated]",
      ].join("\n")).map((device) => device.dev), [ "gpu1" ]);

      assert.deepEqual(parseDiscreteGpuDevices(
        "gpu1: Future NVIDIA discrete accelerator via CUDA"
      ).map((device) => device.dev), [ "gpu1" ]);

      assert.deepEqual(parseGpuDevices(output, true).map((device) => device.dev), [ "gpu2" ]);
      assert.deepEqual(parseGpuDevices(output, null).map((device) => device.dev), [ "gpu1", "gpu2" ]);
    });

    testRows("reported backend annotations are not copied into GPU device specifications", [
      [ "gpu1*[intensity=8]", ":auto[sycl-native]", "auto" ],
      [ "gpu2*[intensity=1]", ":sycl", "sycl" ],
      [ "cpu*8", "" ],
    ], ([ dev, suffix, backend ]) =>
      assert.deepEqual(policy.parseReportedAlgoParam(dev + suffix), backend ? { dev, backend } : { dev }));
  });

  function policyFixture(compiler = "—", backend = "—", profile = "—") {
    const lines = [
      "| Key | Linux | Windows |",
      "| --- | --- | --- |",
      "| dpcpp | dpcpp/mom.node | dpcpp/mom.node |",
      "",
      "| OS | GPU | Compiler | Backend | PearlHash MxNxK/rank |",
      "| --- | --- | --- | --- | --- |",
      `| Linux | Intel | dpcpp | sycl | ${profile} |`,
      "",
      "| Algorithm | OS | GPU | Compiler | Backend |",
      "| --- | --- | --- | --- | --- |",
    ];
    if (compiler !== "—" || backend !== "—") { lines.push(`| foo | Linux | Intel | ${compiler} | ${backend} |`); }
    return lines.join("\n");
  }

  test.describe("Compiler policy validation, worker normalization, and completion contracts", { concurrency: false }, () => {
    test("compiler policy cells reject malformed and duplicate entries", () => {
      const fixture = policyFixture("dpcpp", "—");
      assertRows([
        [ fixture, { foo: { compiler: "dpcpp" }}], [ policyFixture(), {}],
        [ policyFixture("dpcpp", "-"), { foo: { compiler: "dpcpp" }}],
        [ policyFixture("-", "sycl"), { foo: { backend: "sycl" }}],
      ], ([ text, overrides ]) => assert.deepEqual(policyModule.parse(text).policies[0]?.overrides, overrides, text));
      const insertRow = (after, row = after) => policyFixture().replace(after, after + "\n" + row);
      assertThrowsEach(policyModule.parse, [
        [ policyFixture("dpcpp=extra", "—"), /Unknown GPU compiler key: dpcpp=extra/ ],
        [ policyFixture("", ""), /GPU override row is empty/ ],
        [ fixture + "\n| foo | Linux | Intel | — | sycl |", /Duplicate GPU override/ ],
        [ insertRow("| dpcpp | dpcpp/mom.node | dpcpp/mom.node |", "| dpcpp | other/mom.node | other/mom.node |"),
          /duplicate GPU artifact key/i ],
        [ insertRow("| Linux | Intel | dpcpp | sycl | — |"), /Duplicate GPU policy row/ ],
        [ policyFixture("missing", "—"), /Unknown GPU compiler key: missing/ ],
        [ policyFixture("—", "invalid"), /Invalid GPU backend/ ],
      ]);
    });

    test("PearlHash profiles and native shapes enforce safe individual and relational bounds", () => {
      const maxDimension = 1 << 24;
      const maxM = Math.floor(0x7fffffff / 2048 / 32) * 32;
      const maxN = Math.floor(0x7fffffff / 128 / 32) * 32;
      assertRows([
        [ "128", 128, 2048, 128 ], [ 160, 160, 8192, 128 ], [ 131072, 524288, 8192, 128 ],
        [ maxM, 128, 2048, 128 ], [ 128, maxN, 2048, 128 ], [ 128, 128, 65536, 1024 ],
      ], ([ m, n, k, rank ]) =>
        assert.deepEqual(gpuTuning.validatePearlHashShape(m, n, k, rank), { m: Number(m), n, k, rank }));
      assertThrowsEach(shape => Reflect.apply(gpuTuning.validatePearlHashShape, null, shape), [
        [ 96, 128, 2048, 128 ], [ 161, 128, 2048, 128 ], [ maxDimension + 32, 128, 2048, 128 ],
        [ 128, 96, 2048, 128 ], [ 128, 161, 2048, 128 ], [ 128, 128, 960, 128 ],
        [ 128, 128, 1024, 128 ], [ 128, 128, 1025, 128 ], [ 128, 128, 65600, 1024 ],
        [ 128, 128, 16384, 2048 ], [ 128, 128, 3072, 192 ], [ maxM + 32, 128, 2048, 128 ],
        [ 128, maxN + 32, 2048, 128 ], [ 131072, 4194304, 2048, 128 ], [{ toString: () => "128" }, 128, 2048, 128 ],
      ], /PearlHash shape/);
      assert.throws(() => policyModule.parse(policyFixture("—", "—", "128x128x16/16")), /PearlHash profile/);
      assertRows([
        [ `gpu1*[m=${maxDimension}]`, { m: maxDimension }],
        [ "gpu1*[k=1024]", { k: 1024 }], [ "gpu1*[k=65536]", { k: 65536 }], [ "gpu1*[rank=1024]", { rank: 1024 }],
        [ "gpu1*[k=4160;rank=256]", { k: 4160, rank: 256 }], [ "gpu1*[k=2048;rank=128]", { k: 2048, rank: 128 }],
        [ "gpu1*[k=8192;rank=128]", { k: 8192, rank: 128 }], [ "gpu1*[k=16640;rank=256]", { k: 16640, rank: 256 }],
      ], ([ entry, tuning ]) =>
        assert.deepEqual(gpuTuning.parseDeviceEntry(entry, "pearlhash").tuning, tuning, entry));
      assertRows([
        [ "gpu1*[m=96]", /between 128 and 16777216/ ],
        [ `gpu1*[m=${maxDimension + 32}]`, /between 128 and 16777216/ ],
        [ `gpu1*[n=${maxDimension + 32}]`, /between 128 and 16777216/ ],
        [ "gpu1*[m=161]", /multiple of 32/ ],
        [ "gpu1*[k=960]", /between 1024 and 65536/ ], [ "gpu1*[k=65600]", /between 1024 and 65536/ ],
        [ "gpu1*[rank=48]", /between 128 and 1024/ ], [ "gpu1*[rank=64]", /between 128 and 1024/ ],
        [ "gpu1*[rank=2048]", /between 128 and 1024/ ],
      ], ([ entry, pattern ]) => assert.throws(() => gpuTuning.parseDeviceEntry(entry, "pearlhash"), pattern, entry));
    });

    cppTest("PearlHash Merkle reduction stays canonical, bounded, and leaf-preserving", (t) => {
      const reduction = extractCppBlock(readSycl("pearlhash/matrix.inc"), "static size_t reduce_tree(");
      const { fixture, source, executable } = cppFixture(
        t, "mom-pearlhash-merkle-", "pearlhash-merkle.cpp", "pearlhash_merkle");
      const reductionFile = path.join(fixture, "reduce_tree.inc");
      const baseArgs = [ ...cpp17.O1, "-I", repoRoot, "-I", native(), source, "-o", executable ];
      const sanitizerArgs = process.platform === "win32" ? [] : [
        "-fsanitize=address,undefined", "-fsanitize-address-use-after-scope", "-fno-omit-frame-pointer",
        ...noPie,
      ];
      const compile = () => {
        let result = spawnSync("c++", [ ...baseArgs, ...sanitizerArgs ], { encoding: "utf8" });
        // Some host C++ installations expose no sanitizer runtime; retain regular C++17 coverage.
        if (result.status !== 0 && sanitizerArgs.length) { result = spawnSync("c++", baseArgs, { encoding: "utf8" }); }
        assert.equal(result.error, undefined, result.error?.message);
        assert.equal(result.signal, null, result.stderr);
        assert.equal(result.status, 0, result.stderr);
      };
      const mutateOnce = (body, needle, replacement) => {
        assert.equal(body.split(needle).length, 2, "mutation anchor must be unique");
        return body.replace(needle, replacement);
      };
      const variants = [
        { name: "candidate", body: reduction, pass: true },
        { name: "ROOT on an odd intermediate level", body: mutateOnce(reduction,
          "const bool is_root = cnt == 2;", "const bool is_root = cnt == 2 || cnt == 3;"), pass: false },
        { name: "wrong odd carry bytes", body: mutateOnce(reduction,
          "out[byte] = left[byte];", "out[byte] = static_cast<uint8_t>(left[byte] ^ 1u);"), pass: false },
        { name: "ping-pong writes over cached leaves", body: mutateOnce(reduction,
          "const size_t first = static_cast<size_t>(nc);", "const size_t first = 0;"), pass: false },
      ];
      for (const variant of variants) {
        fs.writeFileSync(reductionFile, variant.body);
        compile();
        if (variant.pass) {
          expectRun(executable, [], { timeout: 10000,
            stdout: "PARALLEL_TREE_SOURCE 1128 canonical-root/leaf-cache/bounds/ROOT/layout/reuse cases PASS retained_prefix=20 odd_suffix=12\n" });
        } else {
          expectFailure(executable, variant.name + " unexpectedly passed", { timeout: 10000 });
        }
      }
    });

    test("standalone backend detection selects only a single-vendor host", (t) => {
      const { displayAdapters, detectGpuBackend } = require("../helper/gpu-detect");
      // Windows Node has no sysfs (nor colon-named directories) and no native core to query.
      if (process.platform === "win32") { assert.deepEqual(displayAdapters(), []); }
      // Windows SetupAPI rows: a passthrough VM's virtio console must not hide its only GPU.
      assert.equal(detectGpuBackend([{ vendor: 0x1af4, device: 0x1050, bus: 0 }, { vendor: 0x8086, device: 0xe20b, bus: 1 }]), "intel");
      assert.equal(detectGpuBackend([{ vendor: 0x8086, device: 0x4c8a, bus: 0 }]), "");
      assert.equal(detectGpuBackend([]), "");
      if (process.platform === "win32") { return; }
      const fixture = plainTempDir(t, "mom-gpu-detect-");
      const igpu = [ "0000:00:02.0", "0x8086", "0x4c8a" ], nvidia = [ "0000:01:00.0", "0x10de", "0x2d04" ];
      const cases = [
        [ "A770 alone", [[ "0000:03:00.0", "0x8086", "0x56a0" ]], "intel" ],
        [ "Arc beside its CPU's iGPU", [ igpu, [ "0000:03:00.0", "0x8086", "0xe20b" ]], "intel" ],
        [ "an Intel iGPU alone", [ igpu ], "" ],
        [ "NVIDIA alone", [ nvidia ], "nvidia" ],
        [ "AMD alone", [[ "0000:0a:00.0", "0x1002", "0x7590" ]], "amd" ],
        [ "NVIDIA with a Cirrus console", [ nvidia, [ "0000:00:03.0", "0x1013", "0x00b8" ]], "nvidia" ],
        [ "NVIDIA with an ASPEED BMC", [ nvidia, [ "0000:05:00.0", "0x1a03", "0x2000" ]], "nvidia" ],
        [ "another Cirrus device", [[ "0000:00:03.0", "0x1013", "0x9999" ]], "opencl" ],
        [ "NVIDIA beside an Intel iGPU", [ igpu, nvidia ], "" ],
        [ "NVIDIA and AMD", [ nvidia, [ "0000:0a:00.0", "0x1002", "0x7590" ]], "" ],
        [ "an unknown GPU", [[ "0000:05:00.0", "0x9999", "0x0001" ]], "opencl" ],
        [ "an Intel audio device", [[ "0000:00:1f.3", "0x8086", "0x7ad0", "0x040300" ]], "" ],
        // WSL2 GPU-PV placeholders (WSL2 rental RX 7800 XT host with its CPU's iGPU): Microsoft functions, not GPUs.
        [ "WSL2 GPU-PV placeholders", [[ "3896:00:00.0", "0x1414", "0x008e", "0x030200" ],
          [ "7792:00:00.0", "0x1414", "0x008e", "0x030200" ]], "" ],
        [ "NVIDIA with Hyper-V video", [ nvidia, [ "0000:00:08.0", "0x1414", "0x5353" ]], "nvidia" ],
      ];
      for (const [ name, devices, expected ] of cases) {
        const root = path.join(fixture, name.replace(/\W+/g, "-"));
        for (const [ slot = "", vendor = "", device = "", cls = "0x030000" ] of devices) {
          writeTree(path.join(root, slot), { vendor: vendor + "\n", device: device + "\n", class: cls + "\n" });
        }
        assert.equal(detectGpuBackend(displayAdapters(root)), expected, name);
      }
      assert.deepEqual(displayAdapters(path.join(fixture, "missing")), []);
    });

    test("standalone backend detection falls back to a WSL GPU only without a vendor PCI GPU", () => {
      const { detectGpuBackend, requestWslRocdxg, wslGpuBackend } = require("../helper/gpu-detect");
      const linux = process.platform === "linux";
      // A fake filesystem holding exactly these files (directories are implied).
      const host = (...files) => ({
        exists: (file) => files.some((entry) => entry === file || entry.startsWith(file + "/")),
        list: (directory) => [ ...new Set(files.filter((entry) => entry.startsWith(directory + "/"))
          .map((entry) => entry.slice(directory.length + 1).split("/")[0] ?? "")) ],
      });
      const dxg = "/dev/dxg", dxgOn = { HSA_ENABLE_DXG_DETECTION: "1" };
      const layouts = [
        // Rented AMD containers: the host's ROCm mapped as /opt/rocm-host, the DXG request set by the image.
        [ "WSL2 rental AMD", [ dxg, "/opt/rocm-host/lib/librocdxg.so", "/opt/rocm-host/lib/librocdxg.so.1",
          "/opt/rocm-host/lib/librocdxg.so.1.2.2" ], dxgOn, "amd" ],
        [ "WSL2 rental AMD without the request", [ dxg, "/opt/rocm-host/lib/librocdxg.so" ], {}, "amd" ],
        [ "WSL distro, versioned ROCm only", [ dxg, "/opt/rocm-7.2.0/lib/librocdxg.so.1" ], {}, "amd" ],
        [ "Debian packaging", [ dxg, "/usr/lib/x86_64-linux-gnu/librocdxg.so.1.2.2",
          "/usr/lib/x86_64-linux-gnu/librocdxg.so.1" ], {}, "amd" ],
        [ "a future SONAME only", [ dxg, "/opt/rocm/lib/librocdxg.so.2" ], {}, "amd" ],
        [ "NVIDIA, WSL distro", [ dxg, "/usr/lib/wsl/lib/libcuda.so.1" ], {}, "nvidia" ],
        // Rented NVIDIA containers have no /usr/lib/wsl/lib: the container runtime copies libcuda.
        [ "NVIDIA, system directory", [ dxg, "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
          "/usr/lib/wsl/drivers/nv_dispsi.inf_amd64_c04e95b1b45b2592/nvcuda.dll" ], {}, "nvidia" ],
        [ "NVIDIA, driver store only", [ dxg, "/usr/lib/wsl/drivers/nv_dispsi.inf_amd64_c04e95b1b45b2592/libcuda.so.1.1" ],
          {}, "nvidia" ],
        [ "NVIDIA, container runtime lib64", [ dxg, "/usr/local/nvidia/lib64/libcuda.so.1" ], {}, "nvidia" ],
        [ "a DXG request without AMD's thunk", [ dxg, "/usr/lib/x86_64-linux-gnu/libcuda.so.1" ], dxgOn, "nvidia" ],
        [ "both stacks", [ dxg, "/opt/rocm-host/lib/librocdxg.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1" ], {}, "" ],
        [ "both stacks, DXG requested", [ dxg, "/opt/rocm-host/lib/librocdxg.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1" ],
          dxgOn, "amd" ],
        [ "no stack, DXG requested", [ dxg ], dxgOn, "amd" ],
        [ "no stack", [ dxg ], {}, "" ],
        [ "DXG explicitly off", [ dxg ], { HSA_ENABLE_DXG_DETECTION: "0" }, "" ],
        // Not identities: other names, non-version /opt/rocm-* directories, files below a root's own directory.
        [ "look-alikes", [ dxg, "/opt/rocm-evil/lib/librocdxg.so", "/usr/lib/wsl/lib/librocdxg.so.1x",
          "/opt/rocm-7.2.0/lib/plugins/librocdxg.so", "/usr/lib/libcuda.so.1.extra", "/opt/libcuda.so.1" ], {}, "" ],
        // Native Linux has no /dev/dxg: nothing changes, whatever libraries or requests are present.
        [ "native Linux", [ "/opt/rocm/lib/librocdxg.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1" ], dxgOn, "" ],
      ];
      assertRows(layouts, ([ name, files, env, expected ]) =>
        assert.equal(wslGpuBackend(env, host(...files)), linux ? expected : "", name));
      // AMD on a WSL2 host with the thunk asks the bundled ROCr for DXG; anything else leaves the environment alone.
      const requested = (env, ...files) => { const copy = { ...env }; requestWslRocdxg(copy, host(...files)); return copy; };
      assert.deepEqual(requested({ MOM_GPU_BACKEND: "amd" }, dxg, "/opt/rocm-7.2.0/lib/librocdxg.so.1"),
        { MOM_GPU_BACKEND: "amd", ...(linux ? dxgOn : {}) });
      assertRows([
        [{ MOM_GPU_BACKEND: "amd", HSA_ENABLE_DXG_DETECTION: "0" }, [ dxg, "/opt/rocm-host/lib/librocdxg.so" ]],
        [{ MOM_GPU_BACKEND: "nvidia" }, [ dxg, "/opt/rocm-host/lib/librocdxg.so" ]],
        [{}, [ dxg, "/opt/rocm-host/lib/librocdxg.so" ]],
        [{ MOM_GPU_BACKEND: "amd" }, [ dxg ]],
        [{ MOM_GPU_BACKEND: "amd" }, [ "/opt/rocm-host/lib/librocdxg.so" ]],
      ], ([ env, files ]) => assert.deepEqual(requested(env, ...files), env));
      // A PCI GPU always wins; the WSL result only fills an empty adapter list. WSL2 shows each host GPU as a
      // Microsoft 1414:008e placeholder, whatever its vendor or generation, so no device list is involved.
      assert.equal(detectGpuBackend([], "amd"), "amd");
      const placeholders = [{ vendor: 0x1414, device: 0x008e, bus: 0 }, { vendor: 0x1414, device: 0x008e, bus: 0 }];
      assert.equal(detectGpuBackend(placeholders, "amd"), "amd");
      assert.equal(detectGpuBackend(placeholders, "nvidia"), "nvidia");
      assert.equal(detectGpuBackend([{ vendor: 0x1414, device: 0xffff, bus: 0 }], "nvidia"), "nvidia");
      assert.equal(detectGpuBackend([{ vendor: 0x1af4, device: 0x1050, bus: 0 }], "amd"), "amd");
      assert.equal(detectGpuBackend([{ vendor: 0x10de, device: 0x2d04, bus: 1 }], "amd"), "nvidia");
      assert.equal(detectGpuBackend([{ vendor: 0x8086, device: 0x4c8a, bus: 0 }], "amd"), "");
    });

    test("the JavaScript driver families and roots are the native loader boundary's", () => {
      const { driverFamilies, driverRoots } = require("../helper/gpu-detect");
      const loader = readRepo("runtime/driver-library.cpp");
      const table = extractBetween(loader, "static const DriverFamily driverFamilies[] = {", "};");
      const families = [ ...table.matchAll(/\{"([^"]+)", (true|false), DriverKind::(\w+)\}/g) ]
        .map((match) => ({ prefix: match[1], numbered: match[2] === "true", kind: match[3] }));
      assert.deepEqual(families, driverFamilies);
      const roots = extractBetween(loader, "static const char* const driverRoots[] = {", "};");
      assert.deepEqual([ ...roots.matchAll(/"([^"]+)"/g) ].map((match) => match[1]), driverRoots);
      // The pattern-only root check (for traces) expands the wildcards exactly as the loader's directory scan does.
      const { isDriverRoot } = require("../helper/gpu-detect");
      for (const directory of [ "/opt/rocm/lib", "/opt/rocm-7.2.0/lib", "/opt/rocm-7/lib", "/usr/local/nvidia/lib64",
        "/usr/lib/wsl/drivers/nv_dispsi.inf_amd64_c04e95b1b45b2592", "/usr/lib" ]) { assert.equal(isDriverRoot(directory), true, directory); }
      assertRows([ "/opt/rocm-evil/lib", "/opt/rocm-7.2.0/lib/x", "/opt/rocm-/lib", "/usr/lib/wsl/drivers/..",
        "/usr/lib/wsl/drivers/.hidden", "/usr/lib/wsl/drivers/a/b", "/usr/lib/wsl/drivers", "/tmp", "/usr/lib/" ], (directory) =>
        assert.equal(isDriverRoot(directory), false, directory));
    });

    test("GPU backend and compiler policy boundaries reject prefixes and coercive objects", (t) => {
      assertRows([
        [ "nvidia-extra", "" ], [ "NVIDIA", "nvidia" ], [ "all", "" ], [ "nvidia", "nvidia" ],
      ], ([ value, expected ]) => assert.equal(policyModule.gpuFromEnv({ MOM_GPU_BACKEND: value }), expected, value));
      assert.equal(policyModule.selection("etchash", "future-gpu", "linux"), null);
      const coercive = text => ({ toString: () => text });
      assertThrowsEach(args => policyModule.selection(...args), [
        [[ coercive("etchash"), "intel", "linux" ], /algorithm must be a string/ ],
        [[ "etchash", coercive("intel"), "linux" ], /GPU name must be a string/ ],
        [[ "etchash", "intel", coercive("linux") ], /Platform must be a string/ ],
      ]);
      assert.throws(() => Reflect.apply(policyModule.nvidiaComputeCapability, null, [{
        MOM_NVIDIA_COMPUTE_CAPABILITY: coercive("8.0"),
      }]), /Invalid MOM_NVIDIA_COMPUTE_CAPABILITY/);

      const root = makeAddonTree(t, "mom-policy-contract-", [ "oneapi", "dpcpp-opencl" ]);
      assertThrowsEach(env => Reflect.apply(policyModule.workerEnv, null, [
        "etchash", { ...env, MOM_NATIVE_DIR: root }, "linux",
      ]), [
        [{ MOM_GPU_BACKEND: "intel", MOM_GPU_INDEX: coercive("1") }, /Invalid MOM_GPU_INDEX/ ],
        [{ MOM_GPU_BACKEND: "opencl", MOM_OPENCL_DEVICE_TYPE: coercive("gpu") }, /Invalid MOM_OPENCL_DEVICE_TYPE/ ],
      ]);
    });

    test("PearlHash default M survives CPU worker tuning", () => {
      const api = testJobApi({ ...process.env, MOM_GPU_BACKEND: "intel" });
      const prepare = dev => api.prepareBenchmarkJob({ algo: "pearlhash", dev, blob_hex: "00".repeat(76) });
      for (const [ device, size ] of [[ "cpu", 131072 ], [ "cpu*[m=256]", 256 ]]) {
        const job = prepare("cpu");
        if (device === "cpu") { assert.equal(job.intensity, 131072); }
        tunePearlJob(job, device);
        assertFields(job, { intensity: size, pearlhash_n: size, pearlhash_k: 4096, pearlhash_rank: 256 }, device);
      }
      assertFields(prepare("gpu1"), { pearlhash_k: 2048, pearlhash_rank: 128 });
      const gpu = "gpu1*[m=131072;n=524288;k=8192;rank=128]";
      const mixedJob = prepare(gpu + ",cpu");
      assertFields(mixedJob, { pearlhash_k: 4096, pearlhash_rank: 256 });
      tunePearlJob(mixedJob, gpu);
      assertFields(mixedJob, { pearlhash_k: 8192, pearlhash_rank: 128 });
    });

    const jobTest = (name, run) => test(name, () => run(testJobApi()));

    jobTest("CPU thread batches do not leak into algorithm tuning", api => {
      api.workerRuntimeEnv("ghostrider", "cpu*8");
      assert.equal(api.workerRuntimeEnv("hoohash", "cpu1*8")["MOM_HOOHASH_INTENSITY"], "8");
    });

    jobTest("Intel command-list policy keeps short staged workers off the one-core path", api => {
      for (const algo of [ "c29", "equihash192_7", "zhash" ]) {
        const env = api.workerRuntimeEnv(algo);
        assertProperties(env, { SYCL_UR_USE_LEVEL_ZERO_V2: "0", SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS: "0" });
      }
      assert.equal(api.workerRuntimeEnv("hoohash")["SYCL_UR_USE_LEVEL_ZERO_V2"], undefined);
    });

    test("Linux workers keep Level Zero copies off the copy engine unless the environment says otherwise", () => {
      const copyOffload = "UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD";
      const expected = process.platform === "linux" ? "1" : undefined;
      assertRows([ "pearlhash", "c29", "hoohash" ], (algo) =>
        assert.equal(testJobApi().workerRuntimeEnv(algo)[copyOffload], expected, algo));
      // Workers inherit the miner's environment, so an explicit value reaches them when this layer adds none.
      assert.equal(testJobApi({ ...process.env, [copyOffload]: "0" }).workerRuntimeEnv("pearlhash")[copyOffload],
        undefined);
    });

    jobTest("test-only nonce offsets stay optional but explicit invalid offsets fail", api => {
      const prepare = (algo, dev, bytes, extra) => api.prepareTestJob({ algo, dev, blob_hex: "00".repeat(bytes), ...extra });
      assert.equal(prepare("rx/0", "cpu", 1).nonceoffset, undefined);
      assertFields(prepare("CUCKAROO", "gpu1", 32), { algo: "c29", nonceoffset: undefined });
      assertFields(prepare("pearlhash", "gpu1*[m=256]", 76), { nonceoffset: undefined, noncebytes: 8 });
      assert.throws(() => prepare("rx/0", "cpu", 1, { nonceoffset: 999 }), /Invalid rx\/0 nonce offset/);
      assert.throws(() => prepare("kawpow", "gpu1", 40, { noncebytes: 8 }), /Invalid kawpow nonce offset/);
    });

    jobTest("C30 benchmark normalization rejects a malformed legacy nonce tail", api => {
      const header = "ab".repeat(32);
      const prepare = tail => api.prepareBenchmarkJob({ algo: "c30", dev: "gpu1", blob_hex: header + tail });
      assert.throws(() => prepare("zz".repeat(8)), /Invalid c30 job blob/);
      assertProperties(prepare("0102030405060708"), { blob_hex: header, nonce: "0807060504030201" });
    });

    jobTest("FishHash benchmarks use protocol-valid header and nonce layouts", api => {
      for (const [ name, input, header, offset, extra ] of [
        [ "default job", opts.create_default_opts().job.blob_hex, "00".repeat(180), 172, { noncebytes: 8 }],
        [ "offline prefix", "ab".repeat(32), "ab".repeat(32) + "00".repeat(8), 32 ],
        [ "offline header", "cd".repeat(40), "cd".repeat(40), 32 ],
        [ "pool header", "ef".repeat(180), "ef".repeat(180), 172 ],
      ]) {
        const job = api.prepareBenchmarkJob({ algo: "fishhash", dev: "gpu1", blob_hex: input });
        assertFields(job, { blob_hex: header, nonceoffset: offset, ...extra }, name);
      }
    });

    cppTest("PearlHash emits every captured winner and preserves its seed lifecycle", (t) => {
      const core = readRepo("native/core/execution.inc");
      const branch = extractCppBlock(core,
        "      if (m_dev == DEV::PEARLHASH_GPU) { const uint64_t prev_nonce = m_nonce64;");
      runProbe(plainTempDir(t, "mom-pearl-results-"), "results", `
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "native/job-boundary.h"
constexpr unsigned HASH_LEN = 32;
enum class DEV { PEARLHASH_GPU };
using MessageValues = std::map<std::string, std::string>;
static std::string nonce_to_hex(uint64_t nonce, unsigned width) {
  assert(width == 8);
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(nonce));
  return hex;
}
struct Worker {
  DEV m_dev = DEV::PEARLHASH_GPU;
  uint64_t m_nonce64 = 10, m_target = 1, found_seed = 0;
  struct { unsigned thread_num = 2, pearlhash_seed_stride = 3; } m_shape;
  unsigned claim_calls = 0;
  std::string m_pool_id = "pool", m_worker_id = "worker", m_job_id = "job", m_job_token = "token";
  bool available = true, active = true;
  std::string proof;
  std::vector<std::pair<std::string, MessageValues>> sent;
  // Keep historical gate inputs in this mock so the regression also compiles before the fix.
  uint8_t m_input[76]{};
  unsigned m_input_len = 76, m_batch = 128, m_pearlhash_n = 128, m_pearlhash_k = 2048,
           m_pearlhash_rank = 128, m_pearlhash_cert_version = 3;
  unsigned m_pearlhash_proof_n = 0, m_pearlhash_proof_k = 0, m_pearlhash_proof_rank = 0,
           m_pearlhash_proof_cert_version = 0, m_pearlhash_proof_m = 0;
  std::string m_pearlhash_proof_pool, m_pearlhash_proof_job, m_pearlhash_proof_header;
  std::vector<unsigned> claimed;
  const char* pearlhash_claim(unsigned index, uint8_t* jackpot, uint32_t* factor) {
    ++claim_calls;
    claimed.push_back(index);
    if (!available) return nullptr;
    for (unsigned i = 0; i < HASH_LEN; ++i) jackpot[i] = static_cast<uint8_t>(found_seed);
    *factor = 524288;
    proof = "captured-proof-" + std::to_string(found_seed);
    return proof.c_str();
  }
  std::string bin2hex(const uint8_t* hash, size_t size) {
    std::string hex;
    char digits[3];
    for (size_t i = 0; i < size; ++i) {
      std::snprintf(digits, sizeof(digits), "%02x", hash[i]);
      hex += digits;
    }
    return hex;
  }
  void send_msg(const std::string& name, const MessageValues& values) { sent.emplace_back(name, values); }
  void send_error(const std::string& message) { send_msg("error", {{"message", message}}); }
  void clear_fn() { active = false; }
  void send_last_nonce(uint64_t nonce, unsigned width, const std::string& pool,
                       const std::string& job, const std::string& token) {
    send_msg("last_nonce", {{"nonce", nonce_to_hex(nonce, width)}, {"pool_id", pool},
                            {"job_id", job}, {"job_token", token}});
  }
  void run(int dev_sols, uint64_t dev_nonce) {
    found_seed = dev_nonce;
    for (unsigned once = 0; once < 1; ++once) {
      ${branch}
    }
  }
};
static void expect_result(const Worker& worker, unsigned index, uint64_t seed) {
  const auto& event = worker.sent.at(index);
  assert(event.first == "result" && event.second.size() == 8);
  const auto& result = event.second;
  assert(result.at("nonce") == nonce_to_hex(seed, 8));
  assert(result.at("plain_proof") == "captured-proof-" + std::to_string(seed));
  char byte[3];
  std::snprintf(byte, sizeof(byte), "%02x", static_cast<unsigned>(seed & 255));
  std::string jackpot;
  for (unsigned i = 0; i < HASH_LEN; ++i) jackpot += byte;
  assert(result.at("jackpot") == jackpot && result.at("adjustment_factor") == "524288");
  assert(result.at("pool_id") == worker.m_pool_id && result.at("worker_id") == worker.m_worker_id);
  assert(result.at("job_id") == worker.m_job_id && result.at("job_token") == worker.m_job_token);
}
int main() {
  Worker wins;
  wins.run(1, 10);
  wins.run(1, 16);
  assert(wins.sent.size() == 2 && wins.claim_calls == 2 && wins.m_nonce64 == 22 && wins.active);
  expect_result(wins, 0, 10);
  expect_result(wins, 1, 16);
  Worker retry;
  retry.available = false;
  retry.run(1, 10);
  retry.available = true;
  retry.run(1, 16);
  assert(retry.sent.size() == 2 && retry.claim_calls == 2 && retry.m_nonce64 == 22 && retry.active);
  assert(retry.sent[0].first == "error");
  assert(retry.sent[0].second.at("message") == "PearlHash proof claim unavailable");
  expect_result(retry, 1, 16);
  for (int solutions : {-1, 0}) {
    Worker pending;
    pending.run(solutions, 10);
    assert(pending.sent.empty() && pending.claim_calls == 0 && pending.m_nonce64 == 16 && pending.active);
  }
  // Two winning tiles of one seed are two shares, claimed in capture order.
  Worker pair;
  pair.run(2, 10);
  assert(pair.sent.size() == 2 && pair.claim_calls == 2 && pair.m_nonce64 == 16 && pair.active);
  assert((pair.claimed == std::vector<unsigned>{0, 1}));
  expect_result(pair, 0, 10);
  expect_result(pair, 1, 10);
  Worker no_target;
  no_target.m_target = 0;
  no_target.run(1, 10);
  assert(no_target.sent.empty() && no_target.claim_calls == 0 && no_target.m_nonce64 == 16);
  Worker exhausted;
  exhausted.m_nonce64 = UINT32_MAX - 5;
  exhausted.run(1, exhausted.m_nonce64);
  assert(!exhausted.active && exhausted.sent.size() == 2 && exhausted.claim_calls == 1);
  expect_result(exhausted, 0, UINT32_MAX - 5);
  assert(exhausted.sent[1].first == "last_nonce");
  assert(exhausted.sent[1].second.at("nonce") == nonce_to_hex(UINT32_MAX - 5, 8));
  assert(exhausted.sent[1].second.at("pool_id") == "pool" &&
         exhausted.sent[1].second.at("job_id") == "job" && exhausted.sent[1].second.at("job_token") == "token");
  no_target.m_nonce64 = UINT32_MAX - 5;
  no_target.run(1, no_target.m_nonce64);
  assert(!no_target.active && no_target.sent.empty());
  std::puts("PASS PearlHash captured winners, claims and seed lifecycle");
}
`, { flags: [ ...cpp17.O2, "-I", repoRoot ], stdout: "PASS PearlHash captured winners, claims and seed lifecycle\n" });
    });

    test("tuning environments normalize validated values and native intensity is numeric", () => {
      assert.deepEqual(gpuTuning.tuningEnvironment("zelhash", { slots: "176" }), { MOM_ZELHASH_SLOTS: "176" });
      assert.throws(() => gpuTuning.tuningEnvironment("zelhash", { slots: { toString: () => "176" }}),
        /base-10 integer/);
      for (const [ tuning, expected ] of [[{}, 1 ], [{ intensity: 0 }, 0 ]]) {
        const job = { algo: "kawpow", dev: "" };
        gpuTuning.applyNativeJobTuning(job, { device: "gpu1", processes: 1, tuning }, "kawpow");
        assert.equal(job.intensity, expected);
      }
      assert.throws(() => Reflect.apply(gpuTuning.applyNativeJobTuning, null, [
        { algo: "kawpow", dev: "" },
        { device: "gpu1", processes: 1, tuning: { intensity: { toString: () => "8" }}},
        "kawpow",
      ]), /finite number/);
    });

    cppTest("Windows GPU polling pause bounds timer waits and retains low-CPU fallback", (t) => {
      const current = extractCppBlock(readSycl("runtime.inc"), "void mom_sycl_poll_pause()");
      const bounded = "WaitForSingleObject(timer.handle, 10)";
      assert.equal(current.split(bounded).length, 2);
      // Mutate only the bound: preserve fallback/result handling across diagnostics/refactors.
      const unbounded = current.replace(bounded, "WaitForSingleObject(timer.handle, INFINITE)");
      const { fixture, source, executable } = cppFixture(
        t, "mom-windows-poll-pause-", "windows-poll-pause.cpp", "poll-pause", "probe.cpp");
      for (const baseline of [ true, false ]) {
        writeFiles(fixture, { "poll_pause.inc": baseline ? unbounded : current });
        compileCpp(executable, [ ...cpp17.O2, "-pthread", source ]);
        const scenarios = [ "normal", "lost-signal", "create-failure", "arm-failure", "wait-failure",
          ...(baseline ? [] : [ "timeout-then-signaled", "sequential-workers" ]) ];
        for (const scenario of scenarios) {
          if (baseline && scenario === "lost-signal") {
            const result = spawnSync(executable, [ scenario ], { encoding: "utf8", timeout: 500 });
            assert.match(result.error?.message ?? "", /ETIMEDOUT$/);
            continue;
          }
          const result = expectRun(executable, [ scenario ], {
            timeout: 500,
            stdout: scenario === "sequential-workers" ? /^okay=1 creates=2 arms=4 waits=4 sleeps=0 closes=2 / : /^okay=1 creates=1 /,
          });
          if (!baseline && ![ "create-failure", "arm-failure" ].includes(scenario)) {
            assert.match(result.stdout, /limit=10\n$/);
          }
        }
      }
    });

    cppTest("PearlHash Intel SYCL pacing progresses before low-CPU completion polling", (t) => {
      const host = readSycl("pearlhash/pearlhash.cpp");
      const startMarker = "    attempt_start = std::chrono::steady_clock::now();\n";
      const pacing = extractBetween(host, startMarker, "    st.have_header = true;", { uniqueStart: true });
      assert.ok(pacing.length > startMarker.length, "complete PearlHash pacing/wait block is missing");
      const rebindClock = (text) => text.replaceAll("std::chrono::", "fixture::chrono::")
        .replaceAll("std::this_thread::", "fixture::this_thread::");
      const block = rebindClock(pacing.slice(startMarker.length));
      const wait = rebindClock(extractBlocks(readSycl("lib-internal.h"),
        [ "inline void mom_poll_pause(", "inline void sycl_wait_and_throw(" ], "\n"));
      const { source, executable } = writeCppProbe(plainTempDir(t, "mom-pearl-pacing-"), "pacing", `
#include <cassert>
#include <chrono>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#if !defined(MOM_FIXTURE_NO_BARRIER)
#define SYCL_EXT_ONEAPI_ENQUEUE_BARRIER 1
static constexpr bool has_barrier = true;
#else
static constexpr bool has_barrier = false;
#endif
#define MOM_TEST_CUSTOM_DEVICE
#define MOM_TEST_CUSTOM_EVENT
#define MOM_TEST_CUSTOM_QUEUE
#include "fault-harness.h"
struct EventState {
  unsigned pending = 2, queries = 0, waits = 0;
  bool active = false, progressed = false, complete = false, completed_before_wait = false;
  std::string failure;
  bool wait_error = false;
  int error_kind = 0;
  std::exception_ptr polling_error;
  std::vector<long> sleeps;
  unsigned gpu_queries = 0, opencl_queries = 0;
  unsigned* host_destination = nullptr;
  unsigned plain_waits = 0, recorded_errors = 0, fail_on_query = 0;
  long advance_us = 0;
};
static EventState event_state;
static unsigned pacing_cases, helper_cases;
static void poll(const char* stage) {
  if (event_state.failure == stage)
    throw_fault_kind(event_state.error_kind, stage, nullptr, &event_state.polling_error, 73);
}
enum class PearlHashSearchBackend { sycl, hip_jit, cuda_jit };
namespace sycl {
struct device {
  bool gpu; unsigned vendor;
  bool opencl = false;
  bool is_gpu() const {
    ++event_state.gpu_queries;
    poll("gpu-query");
    return gpu;
  }
  template<class T> unsigned get_info() const { return vendor; }
};
struct event {
  template<class T> sycl::info::event_command_status get_info() {
    ++event_state.queries;
    poll("status-query");
    event_state.progressed = true;
    // A failed AdaptiveCpp command records an error on every status query and never completes.
    if (event_state.fail_on_query && event_state.queries >= event_state.fail_on_query) {
      ++event_state.recorded_errors;
      return sycl::info::event_command_status::running;
    }
    if (event_state.pending) { --event_state.pending; return sycl::info::event_command_status::submitted; }
    event_state.complete = true;
    return sycl::info::event_command_status::complete;
  }
  void wait() { ++event_state.plain_waits; }
  void wait_and_throw() {
    ++event_state.waits;
    event_state.completed_before_wait = event_state.complete;
    event_state.complete = true;
    if (event_state.host_destination) *event_state.host_destination = 1;
    if (event_state.wait_error) throw std::runtime_error("final-wait");
  }
};
}
using Device = sycl::device; using Event = sycl::event;
#if defined(MOM_SYCL_ADAPTIVECPP)
namespace hipsycl::rt {
struct result { std::string what() const { return "CUDA:719"; } };
struct async_error_list {
  unsigned stale = 0;
  std::size_t num_errors() const { return stale + event_state.recorded_errors; }
  template <class F> void pop_each_error(F handler) {
    for (std::size_t i = 0; i < num_errors(); ++i) handler(result{});
    stale = 0; event_state.recorded_errors = 0;
  }
};
struct application { static async_error_list& errors() { static async_error_list list; return list; } };
}
#endif
static constexpr bool mom_sycl_portable_opencl = MOM_FIXTURE_PORTABLE_OPENCL;
static bool mom_is_opencl(const Device& device) {
  ++event_state.opencl_queries;
  poll("opencl-query");
  return device.opencl;
}
struct Queue {
  Device device; unsigned waits = 0, barriers = 0;
  Device get_device() const { return device; }
  void wait_and_throw() { ++waits; }
#if defined(SYCL_EXT_ONEAPI_ENQUEUE_BARRIER)
  Event ext_oneapi_submit_barrier() { ++barriers; event_state.active = true; return {}; }
#endif
};
struct Jit { unsigned waits = 0; void wait(double) { ++waits; } };
struct State { double wait_ema_us; Jit hip{}, cuda{}; bool cuda_tensor = false; };
namespace fixture {
namespace chrono {
using std::chrono::microseconds, std::chrono::seconds, std::chrono::duration, std::chrono::duration_cast;
long elapsed;
struct steady_clock {
  using time_point = std::chrono::steady_clock::time_point;
  static time_point now() { return time_point(microseconds(elapsed)); }
};
}
namespace this_thread {
void sleep_for(chrono::microseconds value) {
  chrono::elapsed += event_state.advance_us;
  const long duration = value.count();
  event_state.sleeps.push_back(duration);
  poll("sleep");
  if (event_state.active) {
    assert(event_state.progressed && event_state.queries > 0);
    assert(duration == 20 || duration == 100);
  }
}
}
}
${wait}
static void run(PearlHashSearchBackend search_backend, bool gpu, unsigned vendor,
                double ema, long elapsed, long sleep, bool opencl = false) {
  ++pacing_cases;
  fixture::chrono::elapsed = elapsed;
  event_state = {};
  auto attempt_start = fixture::chrono::steady_clock::time_point{};
  Queue q{{gpu, vendor, opencl}};
  State st{ema};
${block}
  const bool intel_poll = has_barrier && search_backend == PearlHashSearchBackend::sycl && gpu &&
    vendor == 0x8086 && !opencl;
  const std::vector<long> expected_sleeps = intel_poll ? std::vector<long>{20, 20} :
    sleep > 0 ? std::vector<long>{sleep} : std::vector<long>{};
  assert(event_state.sleeps == expected_sleeps);
  assert(q.barriers == static_cast<unsigned>(intel_poll));
  assert(q.waits == static_cast<unsigned>(search_backend == PearlHashSearchBackend::sycl && !intel_poll));
  assert(event_state.queries == (intel_poll ? 3u : 0u));
  assert(event_state.waits == static_cast<unsigned>(intel_poll));
  assert(!intel_poll || event_state.completed_before_wait);
  assert(st.hip.waits == static_cast<unsigned>(search_backend == PearlHashSearchBackend::hip_jit));
  assert(st.cuda.waits == static_cast<unsigned>(search_backend == PearlHashSearchBackend::cuda_jit));
}
static void check_helper(bool gpu, unsigned pending, const std::string& failure = {},
                         int kind = 0, bool cleanup_error = false, bool opencl = false) {
  ++helper_cases;
  event_state = {};
  event_state.active = true;
  event_state.pending = pending;
  event_state.failure = failure;
  event_state.error_kind = kind;
  event_state.wait_error = cleanup_error || failure == "final-wait";
  unsigned host_destination = 0;
  event_state.host_destination = &host_destination;
  bool committed = false;
  const auto caught = capture_exception([&] {
    sycl_wait_and_throw(Event{}, Device{gpu, 0x8086, opencl});
    committed = true;
  });
  assert(static_cast<bool>(caught) == !failure.empty());
  assert(committed == failure.empty());
  if (event_state.polling_error) {
    assert(caught == event_state.polling_error);
  } else if (caught) {
    try {
      std::rethrow_exception(caught);
    } catch (const std::runtime_error& error) {
      assert(error.what() == failure);
    }
  }
  const bool polling = gpu && !(mom_sycl_portable_opencl && opencl);
  const bool predicate_error = failure == "gpu-query" || failure == "opencl-query";
  const unsigned sleeps = predicate_error || !polling || failure == "status-query" ? 0 : failure == "sleep" ? 1 : pending;
  assert(event_state.sleeps.size() == sleeps);
  for (unsigned i = 0; i < sleeps; ++i) assert(event_state.sleeps[i] == (i < 10 ? 20 : 100));
  const auto queries = predicate_error || !polling ? 0u : event_state.polling_error ? 1u : pending + 1;
  assert(event_state.queries == queries);
  assert(event_state.opencl_queries == (mom_sycl_portable_opencl ? 1u : 0u));
  assert(event_state.gpu_queries == (mom_sycl_portable_opencl && (opencl || failure == "opencl-query") ? 0u : 1u));
  assert(event_state.waits == 1 && event_state.complete && host_destination == 1);
  assert(!polling || event_state.polling_error || event_state.completed_before_wait);
}
#if defined(MOM_SYCL_ADAPTIVECPP)
// A command whose status queries record errors raises a device error once it has been incomplete for a second, after
// a plain wait and without the handler-calling wait; stale errors and a slow command alone do not.
static void check_acpp(bool failing, unsigned stale) {
  event_state = {};
  event_state.pending = 40;
  event_state.advance_us = 100000;
  if (failing) event_state.fail_on_query = 3;
  hipsycl::rt::application::errors().stale = stale;
  fixture::chrono::elapsed = 0;
  std::string caught;
  try {
    sycl_wait_and_throw(Event{}, Device{true, 0x10de});
  } catch (const sycl::exception& error) {
    caught = error.what();
  }
  assert((caught == "AdaptiveCpp device error: CUDA:719") == failing);
  assert(event_state.plain_waits == static_cast<unsigned>(failing));
  assert(event_state.waits == static_cast<unsigned>(!failing));
  assert(!failing || (event_state.sleeps.size() >= 10 && event_state.sleeps.size() <= 11));
  assert(!failing || hipsycl::rt::application::errors().num_errors() == 0);
  hipsycl::rt::application::errors().stale = 0;
}
#endif
int main() {
  using B = PearlHashSearchBackend;
#if defined(MOM_SYCL_ADAPTIVECPP)
  for (bool failing : {true, false})
    for (unsigned stale : {0u, 2u}) check_acpp(failing, stale);
#endif
  for (int ema : {10000, 2001, 2000, 0}) run(B::sycl, true, 0x8086, ema, 0, 0);
  run(B::sycl, false, 0x8086, 10000, 0, 9000);
  for (unsigned vendor : {0x1002u, 0x10deu, 0u}) run(B::sycl, true, vendor, 10000, 0, 9000);
  for (B backend : {B::hip_jit, B::cuda_jit}) run(backend, true, 0x8086, 10000, 0, 9000);
  run(B::sycl, true, 0x1002, 2000, 0, 0);
  run(B::sycl, true, 0x1002, 2001, 0, 1800);
  run(B::sycl, true, 0x1002, 10000, 9000, 0);
  run(B::sycl, true, 0x1002, 10000, 8999, 1);
  run(B::sycl, true, 0x8086, 10000, 0, 0, true);
  run(B::sycl, true, 0x1002, 10000, 0, 9000, true);
  run(B::sycl, false, 0x8086, 10000, 0, 9000, true);
  for (unsigned pending : {0u, 3u, 12u}) check_helper(true, pending);
  check_helper(false, 3);
  check_helper(true, 0, "final-wait");
  check_helper(false, 3, "final-wait");
  check_helper(true, 3, {}, 0, false, true);
  check_helper(true, 3, "final-wait", 0, false, true);
  for (int kind : {0, 1, 2}) {
    for (bool cleanup_error : {false, true}) {
      check_helper(true, 3, "status-query", kind, cleanup_error);
      check_helper(true, 3, "sleep", kind, cleanup_error);
      for (bool gpu : {true, false}) {
        check_helper(gpu, 3, "gpu-query", kind, cleanup_error);
        if (mom_sycl_portable_opencl) check_helper(gpu, 3, "opencl-query", kind, cleanup_error);
      }
    }
  }
  std::printf("PASS PearlHash actual-source pacing/polling: %u pacing + %u helper cases; barrier=%s; portable_opencl=%d\\n",
              pacing_cases, helper_cases, has_barrier ? "available" : "absent", mom_sycl_portable_opencl);
}
`);
      // The AdaptiveCpp build adds its recorded-error bound to the same polling helper.
      for (const [ available, portable, adaptivecpp ] of [[ true, false, false ], [ true, true, false ],
        [ false, false, false ], [ false, true, false ], [ true, false, true ]]) {
        const flags = [
          ...(available ? [] : [ "-DMOM_FIXTURE_NO_BARRIER=1" ]),
          `-DMOM_FIXTURE_PORTABLE_OPENCL=${Number(portable)}`,
          ...(adaptivecpp ? [ "-DMOM_SYCL_ADAPTIVECPP=1" ] : []),
        ];
        const barrier = available ? "available" : "absent";
        const output = `17 pacing + ${portable ? 44 : 32} helper cases; barrier=${barrier}`;
        runCpp(executable, [ ...cpp17.O2, ...flags, source ], {
          stdout: `PASS PearlHash actual-source pacing/polling: ${output}; portable_opencl=${Number(portable)}\n`,
        });
      }
    });

    cppTest("SYCL host readback faults retain actual storage through unwind", (t) => {
      const library = readSycl("lib-internal.h"), nexa = readSycl("nexapow/sycl-pipeline.inc");
      const monolithic = expandedSycl("nexapow/nexapow.cpp"), equi = readSycl("equihash192-7/session.h");
      const nexaOwners = extractBetween(nexa, "  uint32_t search(sycl::queue&", "    if (!found.count)")
        .split("\n").filter(line => /SearchResult found|MomSyclHostTransferGuard host_transfers/.test(line)).join("\n") + "\n";
      const monolithicOwners = extractBetween(monolithic, "  state.init_portable();", "  if (!found.count)")
        .split("\n").filter(line => /Result found|MomSyclHostTransferGuard host_transfers/.test(line)).join("\n") + "\n";
      const statusOwners = extractBetween(equi, "    std::array<std::uint64_t, 10> input{};", "    return finish_layout<ActiveArena>(")
        .split("\n").filter(line => /std::array<std::uint64_t, 10> input|std::uint32_t status\[4\]|MomSyclHostTransferGuard input_transfer/.test(line)).join("\n") + "\n";
      // The HIP branch waits natively; the host fixture compiles the polled branch.
      const statusCopy = extractBetween(equi, "    constexpr std::size_t status_bytes =", "    std::uint32_t overflow =");
      const routes = [
        { id: 1, name: "Nexa found", owner: "    SearchResult found{};\n", guard: "    MomSyclHostTransferGuard host_transfers(queue, \"nexapow staged host transfers\");\n",
          entry: nexaOwners + extractBetween(nexa, "    sycl_wait_and_throw(queue.memcpy(&found,", "    if (!found.count)") },
        { id: 2, name: "Equihash status", owner: "    std::uint32_t status[4]{};\n", guard: "    MomSyclHostTransferGuard input_transfer(queue_, \"equihash192_7 input upload\");\n",
          entry: statusOwners + statusCopy },
        { id: 3, name: "Equihash overflow counts", entry: statusOwners + statusCopy +
          extractBetween(equi, "    std::uint32_t overflow =", "    if (root_count > root_capacity)") },
        { id: 4, name: "Nexa monolithic found", owner: "  Result found{};\n", guard: "  MomSyclHostTransferGuard host_transfers(state.queue, \"nexapow monolithic host transfers\");\n",
          entry: monolithicOwners + extractBetween(monolithic, "  sycl_wait_and_throw(state.queue.memcpy(&found,", "  if (!found.count)") },
      ];
      const { fixture, source } = cppFixture(t, "mom-readback-wait-", "readback-wait-fault.cpp", "probe", "readback.cpp");
      let unexposedMonolithicNegatives = 0;
      writeEnvFlagParser(fixture);
      writeFiles(fixture, {
        "wait.inc": extractBlocks(library, [ "inline void mom_poll_pause(", "inline void sycl_wait_and_throw(" ], "\n"),
        "cleanup.inc": extractBlocks(library, [ "inline void sycl_log_cleanup_exception(",
          "inline void sycl_cleanup_noexcept(", "class MomSyclHostTransferGuard {" ]) + ";\n",
        "search-result.inc": extractCppBlock(nexa, "struct SearchResult {") + ";\n",
        "monolithic-result.inc": extractCppBlock(monolithic, "struct Result {") + ";\n",
      });
      for (const route of routes) {
        if (route.owner && route.guard) {
          assert.ok(route.entry.includes(route.owner) && route.entry.includes(route.guard), route.name);
        } else {
          assert.match(route.entry, /^\s*MomSyclHostTransferGuard overflow_transfer[^\n]+\n/m, route.name);
        }
        // Revert only the lifetime placement/local guard. The actual copy expression retains
        // the compiler's legal argument order; GCC commonly queries before accepting a copy.
        // Monolithic Nexa instead passes its cached device and faults the accepted copy's wait.
        const baseline = route.owner && route.guard ?
          route.entry.replace(route.owner, "").replace(route.guard, route.guard + route.owner) :
          route.entry.replace(/^\s*MomSyclHostTransferGuard overflow_transfer[^\n]+\n/m, "");
        let baselineHealthy = null;
        for (const [ variant, entry ] of [[ "baseline", baseline ], [ "current", route.entry ]]) {
          writeFiles(fixture, { "entry.inc": entry });
          const executable = path.join(fixture, "readback-" + route.id + "-" + variant);
          compileCpp(executable, [ "-std=c++17", "-O0", "-g", "-fno-pie", "-no-pie", "-fsanitize=address",
            "-fsanitize-address-use-after-scope", "-DROUTE=" + route.id, source ]);
          const env = { ...process.env, ASAN_OPTIONS: "abort_on_error=0:exitcode=70:detect_leaks=0" };
          const healthy = spawnOk(executable, [ "0", "0", "0" ], { encoding: "utf8", env });
          const counts = /^PASS original=0 copies=(\d+) waits=(\d+) drains=(\d+) pending=0\n$/.exec(healthy.stdout);
          assert.ok(counts, route.name + " must record the healthy wait trace");
          const trace = { copies: Number(counts[1]), waits: Number(counts[2]), drains: Number(counts[3]) };
          if (variant === "baseline") {
            baselineHealthy = trace;
          } else {
            assert.ok(baselineHealthy);
            // Overflow already throws; only its added local lifetime guard may add a drain.
            assert.deepEqual(trace, {
              copies: baselineHealthy.copies, waits: baselineHealthy.waits,
              drains: baselineHealthy.drains + Number(route.id === 3),
            });
          }
          for (const kind of [ 0, 1, 2 ]) {
            for (const secondary of [ 0, 1 ]) {
              const result = spawnSync(executable, [ "1", String(kind), String(secondary) ], { encoding: "utf8", env });
              assertProperties(result, { error: undefined, signal: null });
              const order = /(?:QUERY|WAIT) order=(copy-first|query-first) copies=([0-9]+)/.exec(result.stdout);
              assert.ok(order, route.name + " must record its fault boundary and accepted copies");
              // GCC may leave a trivial stack object's bytes unpoisoned during exception unwind.
              // Keep that baseline explicitly inconclusive; Clang's ASan exposes the same scope bug.
              const unpoisonedBaseline = route.id === 4 && variant === "baseline" && result.status === 0;
              if (unexposedMonolithicNegatives || unpoisonedBaseline) { unexposedMonolithicNegatives += Number(unpoisonedBaseline); }
              if (variant === "baseline" && order[1] === "copy-first" && !unpoisonedBaseline) {
                assert.equal(result.status, 70, result.stderr);
                assert.match(result.stderr, /AddressSanitizer: (stack-use-after-scope|heap-use-after-free)/);
              } else {
                assert.equal(result.status, 0, result.stderr);
                assert.match(result.stdout, /PASS original=1 .*pending=0/);
              }
            }
          }
        }
      }
      if (unexposedMonolithicNegatives) {
        t.diagnostic("Monolithic baseline lifetime negative not exposed by this compiler's unwind poisoning: " +
        unexposedMonolithicNegatives + " negative controls remain inconclusive; fixed lifetime checks still enforced");
      }
    });

    cppTest("CN/gpu completes kernels before readback without startup or stale-batch pacing", (t) => {
      const cn = path.join(__dirname, "../sycl/cn-gpu");
      const entry = fs.readFileSync(path.join(cn, "cn-gpu.cpp"), "utf8");
      const finalMarker = "  sycl::event final_event =";
      assert.equal(entry.split(finalMarker).length, 2, "one final-kernel submission");
      const finalStart = entry.indexOf(finalMarker);
      // The submission closes at the statement's indentation; the kernel lambda closes two spaces deeper.
      const submitClose = "\n  });", submitEnd = entry.indexOf(submitClose, finalStart);
      const end = entry.lastIndexOf("\n}");
      assert.ok(submitEnd > finalStart && end > submitEnd && entry.slice(end).trim() === "}");
      const tail = entry.slice(submitEnd + submitClose.length, end)
        .replaceAll("std::chrono::steady_clock::now()", "fixture::clock::now()")
        .replaceAll("std::this_thread::sleep_until", "fixture::sleep_until");
      const finalBodyStart = entry.indexOf("uint64_t* const spad = &d_spads[25 * t];", finalStart);
      const finalBodyEnd = entry.indexOf("out[3] = spad[3];", finalBodyStart);
      assert.ok(finalBodyStart > finalStart && finalBodyEnd > finalBodyStart && finalBodyEnd < submitEnd);
      const finalBody = entry.slice(finalBodyStart, finalBodyEnd + "out[3] = spad[3];".length);
      const starts = [ ...entry.matchAll(/const auto batch_start\s*=\s*std::chrono::steady_clock::now\(\);[^\n]*/g) ];
      assert.ok(starts.length <= 1);
      const startMatch = starts[0];
      const batchStart = startMatch ? startMatch[0]
        .replaceAll("std::chrono::steady_clock::now()", "fixture::clock::now()") : "";
      const fixture = plainTempDir(t, "mom-cn-readback-");
      const { source, executable } = writeCppProbe(fixture, "readback", String.raw`
#include <bit>
#include <chrono>
#include "fault-harness.h"

#include "launch.h"
template <typename T> inline T mom_rotate(const T value, const T amount) {
  return std::rotl(value, static_cast<int>(amount & (sizeof(T) * 8 - 1)));
}
template <typename T> inline T mom_bitselect(const T a, const T b, const T c) {
  return (a & ~c) | (b & c);
}
#include "crypto.inc"

namespace fixture {
inline int64_t now_us = 0;
inline unsigned sleep_calls = 0;
struct clock {
  static std::chrono::steady_clock::time_point now() {
    return std::chrono::steady_clock::time_point{std::chrono::microseconds{now_us}};
  }
};
inline void sleep_until(const std::chrono::steady_clock::time_point deadline) {
  ++sleep_calls;
  now_us = std::max(now_us, std::chrono::duration_cast<std::chrono::microseconds>(
                                deadline.time_since_epoch()).count());
}

constexpr size_t HASH_LEN = 32;
enum class Failure { none, final_pending, final_retired, copy_submit, copy_pending, copy_retired,
                     buffer_read };
enum class Kind { final, copy };
struct Context {
  unsigned batch;
  Failure failure;
  bool kernels_done = false;
  bool copy_done = false;
  bool consumed = false;
  bool kernels_ready_at_copy = true;
  bool submission_pending = true;
  unsigned final_waits = 0;
  unsigned copy_submits = 0;
  unsigned copy_waits = 0;
  unsigned buffer_reads = 0;
  alignas(uint64_t) std::array<uint8_t, 4 * HASH_LEN> device_bytes{};
  std::array<uint64_t, 4 * 25> spads{};
  PendingCopy copy{};

  void inject(Failure stage, const char* message) const {
    if (failure == stage) throw std::runtime_error(message);
  }
  void finish_kernels() {
    if (kernels_done) return;
    inject(Failure::final_pending, "final-pending");
    auto* const d_spads = spads.data();
    auto* const d_outputs = device_bytes.data();
    for (unsigned t = 0; t < batch; ++t) {
${finalBody}
    }
    kernels_done = true;
    now_us += 300;
    inject(Failure::final_retired, "final-retired");
  }
};
struct Event { Context* context; Kind kind; };
struct Queue {
  Context* context;
  bool khr_empty() {
    context->submission_pending = false;
    return false;
  }
  Event memcpy(uint8_t* destination, const uint8_t* source, const size_t bytes) {
    context->submission_pending = true;
    ++context->copy_submits;
    context->kernels_ready_at_copy &= context->kernels_done;
    context->inject(Failure::copy_submit, "copy-submit");
    context->copy = {destination, source, bytes};
    return {context, Kind::copy};
  }
};
struct Buffer {
  Context* context;
  void read(uint8_t* destination, const size_t bytes) {
    ++context->buffer_reads;
    context->kernels_ready_at_copy &= context->kernels_done;
    context->inject(Failure::buffer_read, "buffer-read");
    std::memcpy(destination, context->device_bytes.data(), bytes);
    context->copy_done = true;
  }
};
struct State {
  int device = 0;
  bool shared_io;
  // Superset lets the same fixture execute historical and fixed source blocks.
  double wait_ema_us = 0;
  bool wait_warmup_done = false;
  Buffer buffered_outputs;
};

inline void sycl_wait_and_throw(const Event event, const int) {
  auto& context = *event.context;
#if defined(MOM_CN_REQUIRE_SUBMISSION)
  if (context.submission_pending)
    throw std::runtime_error("unsubmitted-command");
#endif
  if (event.kind == Kind::final) {
    ++context.final_waits;
    context.finish_kernels();
    return;
  }
  ++context.copy_waits;
  // An in-order queue eventually retires earlier kernels, but this cannot repair a
  // host driver that blocks while submitting the copy, before returning this event.
  context.finish_kernels();
  context.inject(Failure::copy_pending, "copy-pending");
  std::memcpy(context.copy.destination, context.copy.source, context.copy.bytes);
  context.copy_done = true;
  now_us += 30;
  context.inject(Failure::copy_retired, "copy-retired");
}

template <bool mom_sycl_portable_opencl>
void readback(State& state, Context& context, uint8_t* output, const size_t output_bytes) {
  Queue q{&context};
  [[maybe_unused]] auto* const d_outputs = context.device_bytes.data();
  const Event final_event{&context, Kind::final};
${batchStart}
${tail}
}

unsigned checks = 0;
unsigned failures = 0;
void require(const bool condition, const char* const route, const char* const label) {
  ++checks;
  if (condition)
    return;
  ++failures;
  std::fprintf(stderr, "FAIL %s: %s\n", route, label);
}

template <bool Portable>
void run(const bool shared, const unsigned batch, const Failure failure,
         const double stale_ema, const bool warmup) {
  const char* const route = Portable ? "portable-buffer" : shared ? "shared-USM" : "device-USM";
  now_us = 0;
  sleep_calls = 0;
  Context context{batch, failure};
  context.device_bytes.fill(0xd7);
  std::array<uint8_t, 4 * HASH_LEN + 16> output;
  output.fill(0x5a);
  const auto untouched = output;
  // Varied nonce-bearing inputs seed existing Keccak state; CN's preceding GPU
  // arithmetic is deliberately not modeled or claimed validated by this test.
  std::array<uint8_t, 4 * 80> inputs{};
  for (size_t i = 0; i < inputs.size(); ++i)
    inputs[i] = static_cast<uint8_t>((i * 37 + batch * 11) & 255);
  const auto original_inputs = inputs;
  for (size_t i = 0; i < context.spads.size(); ++i)
    context.spads[i] = uint64_t{inputs[i % inputs.size()]} * 0x0101010101010101ULL + i;
  auto oracle = context.spads;
  std::array<uint8_t, 4 * HASH_LEN> expected{};
  for (unsigned t = 0; t < batch; ++t) {
    keccak(oracle.data() + 25 * t);
    std::memcpy(expected.data() + HASH_LEN * t, oracle.data() + 25 * t, HASH_LEN);
  }
  State state{0, shared, stale_ema, warmup, Buffer{&context}};
  std::string error;
  try {
    readback<Portable>(state, context, output.data(), HASH_LEN * batch);
    context.consumed = true;
  } catch (const std::exception& e) {
    error = e.what();
  }
  require(context.final_waits == 1, route, "exactly one final-kernel wait");
  require(context.kernels_ready_at_copy, route, "kernels complete before any readback submission");
  require(sleep_calls == 0, route, "no stale-EMA pre-read sleep");
  require(state.wait_ema_us == stale_ema && state.wait_warmup_done == warmup,
          route, "readback has no EMA/warmup state mutation");
  require(inputs == original_inputs, route, "nonce-bearing input bytes unchanged");
  require(std::equal(output.begin() + HASH_LEN * batch, output.end(),
                     untouched.begin() + HASH_LEN * batch), route, "padding and output guard unchanged");
  if (failure == Failure::none) {
    require(error.empty() && context.consumed, route, "successful result consumed");
    require(context.kernels_done, route, "final kernel finished");
    require(std::equal(output.begin(), output.begin() + HASH_LEN * batch, expected.begin()),
            route, "production final-Keccak/hash output bytes unchanged");
  } else {
    // Expected messages are independent of the mocked submission, completion and read calls.
    constexpr const char* errors[] = {"", "final-pending", "final-retired", "copy-submit",
                                     "copy-pending", "copy-retired", "buffer-read"};
    require(error == errors[static_cast<unsigned>(failure)] && !context.consumed, route, "original error prevents consumption");
    if (failure != Failure::copy_retired)
      require(output == untouched, route, "failure before readback leaves host output untouched");
    if (failure == Failure::final_pending || failure == Failure::final_retired)
      require(context.copy_submits == 0 && context.buffer_reads == 0,
              route, "final-kernel error prevents all readback");
  }
  if constexpr (Portable) {
    if (failure == Failure::none || failure == Failure::buffer_read)
      require(context.buffer_reads == 1, route, "one buffered host read");
    require(context.copy_submits == 0 && context.copy_waits == 0, route, "no USM copy for buffer route");
  } else if (shared) {
    require(context.copy_submits == 0 && context.copy_waits == 0 && context.buffer_reads == 0,
            route, "shared route uses host memcpy only");
  } else {
    if (failure == Failure::none || failure == Failure::copy_pending || failure == Failure::copy_retired)
      require(context.copy_submits == 1 && context.copy_waits == 1,
              route, "deferred device copy waited exactly once");
    if (failure == Failure::copy_submit)
      require(context.copy_submits == 1 && context.copy_waits == 0,
              route, "submission failure cannot wait a nonexistent event");
    if (failure == Failure::none)
      require(context.copy_done, route, "device copy completed before consumption");
  }
}
} // namespace fixture

int main() {
  using namespace fixture;
  const auto all_routes = [](unsigned batch, Failure failure, double ema, bool warmup) {
    for (bool shared : {false, true}) run<false>(shared, batch, failure, ema, warmup);
    for (bool shared : {false, true}) run<true>(shared, batch, failure, ema, warmup);
  };
  for (unsigned batch : {1U, 2U, 3U, 4U})
    for (double ema : {0.0, 8000000.0})
      for (bool warmup : {false, true}) all_routes(batch, Failure::none, ema, warmup);
  for (Failure failure : {Failure::final_pending, Failure::final_retired}) all_routes(3, failure, 0, false);
  for (const Failure failure : {Failure::copy_submit, Failure::copy_pending, Failure::copy_retired})
    run<false>(false, 3, failure, 0, false);
  run<true>(false, 3, Failure::buffer_read, 0, false);
  std::printf("CN/GPU source-derived readback host fixture: %u checks, %u failures\n", checks, failures);
  return failures ? 1 : 0;
}

`);
      const before = path.join(fixture, "without-submission.cpp");
      // Remove only the progress kick from the same source-derived readback scope.
      assert.ok(tail.includes("(void)q.khr_empty();"), "readback must kick queue progress");
      fs.writeFileSync(before, fs.readFileSync(source, "utf8").replaceAll("(void)q.khr_empty();", ""));
      for (const mode of [ "ordinary", "windows-hip", "without-submission" ]) {
        const flags = mode === "ordinary"
          ? []
          : [ "-D_WIN32", "-DMOM_SYCL_ADAPTIVECPP", "-DMOM_SYCL_HAS_HIP", "-DMOM_CN_REQUIRE_SUBMISSION" ];
        compileCpp(executable, [ "-std=c++20", "-O2", ...cppWarnings, "-pedantic", ...flags,
          "-I", cn, mode === "without-submission" ? before : source ]);
        if (mode === "without-submission") {
          expectFailure(executable, "unsubmitted work must fail the same readback assertions");
        } else {
          expectRun(executable, [], { stdout: "CN/GPU source-derived readback host fixture: 802 checks, 0 failures\n" });
        }
      }
    });
  });

  test.describe("Source-JIT fallback boundaries, parameter probes, and GPU/Pearl tuning", { concurrency: false },
    () => {
      cppTest("NVRTC compiler API header compiles without CUDA driver headers", (t) => {
        const headerPath = path.resolve(syclRoot, "nvrtc-api.h");
        const fixture = plainTempDir(t, "mom-nvrtc-header-"), source = path.join(fixture, "nvrtc_api_header.cpp");
        writeFiles(fixture, {
          "nvrtc.h": `
#pragma once
#include <stddef.h>
using nvrtcProgram = void*;
using nvrtcResult = int;
inline constexpr nvrtcResult NVRTC_SUCCESS = 0;
nvrtcResult nvrtcVersion(int*, int*);
nvrtcResult nvrtcCreateProgram(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
nvrtcResult nvrtcCompileProgram(nvrtcProgram, int, const char* const*);
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram, size_t*);
nvrtcResult nvrtcGetProgramLog(nvrtcProgram, char*);
nvrtcResult nvrtcGetPTXSize(nvrtcProgram, size_t*);
nvrtcResult nvrtcGetPTX(nvrtcProgram, char*);
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram, size_t*);
nvrtcResult nvrtcGetCUBIN(nvrtcProgram, char*);
nvrtcResult nvrtcGetNumSupportedArchs(int*);
nvrtcResult nvrtcGetSupportedArchs(int*);
nvrtcResult nvrtcDestroyProgram(nvrtcProgram*);
const char* nvrtcGetErrorString(nvrtcResult);
`,
          "nvrtc_api_header.cpp": `#include "${headerPath}"
static_assert(sizeof(mom::NvrtcApi) > 0);
static_assert(sizeof(mom::NvrtcProgram) > 0);
`,
        });
        assert.equal(fs.existsSync(path.join(fixture, "cuda.h")), false);
        for (const mode of [ "dynamic", "static" ]) {
          spawnOk("c++", [ "-std=c++17", ...cppWarnings, "-pedantic",
            "-fsyntax-only", ...(mode === "static" ? [ "-DMOM_STATIC_NVRTC" ] : []), "-I", fixture, source ],
          { encoding: "utf8", timeout: 30000 }, mode);
        }
      });

      cppTest("All native algorithms share the managed NVRTC compiler with legacy fallbacks", async (t) => {
        const header = readSycl("nvrtc-api.h"), driverHeader = readSycl("cuda-api.h");
        const fixture = plainTempDir(t, "mom-nvrtc-shared-");
        // The driver rule lives with the CUDA driver contract; only its NVRTC check is compiled here.
        writeFiles(fixture, {
          "loader.inc": extractCppBlock(header, "class NvrtcApi {") + ";\n" +
            extractBlocks(driverHeader, [ "inline bool cuda_driver_loads(", "inline void require_nvrtc_driver(" ]),
        });
        const check = (executable, mode) => expectRun(executable, [ mode ], {
          timeout: 10000, stdout: `SHARED_NVRTC_LOADER_PASS mode=${mode} GPU_calls=0\n`,
        });
        const executable = buildNative(fixture, "nvrtc-loader", { timeout: 30000 });
        for (const mode of [ "managed", "unversioned", "alias13", "legacy", "none",
          "missing-version", "missing-cubin", "missing-required", "missing-builtins" ]) {
          await t.test(mode, () => check(executable, mode));
        }
        await t.test("static archive binding performs no dynamic loader calls", () =>
          check(buildNative(fixture, "nvrtc-loader", {
            flags: [ ...cpp17.O2, "-DMOM_STATIC_NVRTC" ], timeout: 30000, binary: "static-loader",
          }), "static"));
      });

      // Both RTC mocks share fault indexes 0-14. Keep the compiler-specific diagnostics and route names.
      function rtcLifetimeCases(hip) {
        const fallback = hip ? "preserves" : "retains";
        const cases = [
          (hip ? "successful compilation" : "success") + " releases before module loading",
          "unavailable API creates no program", "failed creation with a null handle", "failed creation with a returned handle",
          ...[ "compile", "log-size", "log retrieval" ].map(stage => `${stage} failure ${fallback} diagnostic fallback`),
          ...[ "code-size", "code retrieval", "log allocation", "code allocation" ].map(stage => `${stage} failure releases the program`),
          `unsupported ${hip ? "architecture" : "capability"} creates no program`, "null program is not destroyed",
        ];
        return cases.entries();
      }

      // Each compiler has its own numbered diagnostics but the probes share their argv and owner controls.
      async function rtcVariants(t, executable, names, cases, stdout, diagnostic) {
        for (const [ variant, name ] of names.entries()) {
          await t.test(name, { concurrency: false }, async group => {
            for (const [ id, description ] of cases(name)) {
              await group.test(`${name}: ${description}`, () =>
                expectRun(executable, [ String(variant + 1), String(id) ], { stdout, stderr: diagnostic?.(name, id) }));
            }
          });
        }
      }

      async function rtcOwners(t, executable, extra = []) {
        for (const [ id, name, stdout ] of [
          [ 13, "empty owner/reset is a no-op", "PASS empty owner\n" ],
          [ 14, "reset and destructor do not repeat destruction", "PASS explicit reset\n" ],
          ...extra,
        ]) {
          await t.test(name, () => expectRun(executable, [ "1", String(id) ], { stdout }));
        }
      }

      cppTest("NVRTC temporary programs release once across source-JIT failures", async (t) => {
        const cudaHeader = readSycl("cuda-api.h"), nvrtcHeader = readSycl("nvrtc-api.h");
        const helpers = cudaHeader.indexOf("inline void cuda_check(");
        const cudaNamespaceEnd = cudaHeader.lastIndexOf("} // namespace mom");
        assert.ok(helpers >= 0 && cudaNamespaceEnd > helpers);
        const { fixture, source, executable } = cppFixture(t, "mom-nvrtc-program-", "nvrtc-program.cpp", "nvrtc_program");
        const pearl = readSycl("pearlhash/cuda-search.inc");
        const pearlEnd = pearl.indexOf("  void launch(");
        const pearlDestructor = pearl.indexOf("  ~PearlHashCudaSearch()");
        const pearlClassEnd = pearl.indexOf("\n};", pearlDestructor);
        assert.ok(pearlEnd > 0 && pearlDestructor > pearlEnd && pearlClassEnd > pearlDestructor);
        writeFiles(fixture, {
          "api.inc": `#include "${path.join(syclRoot, "rtc-program.h")}"\nnamespace mom {\n` +
            cudaHeader.slice(helpers, cudaNamespaceEnd) + nvrtcHeader.slice(nvrtcHeader.indexOf("using NvrtcProgram =")),
          "pearl.inc": pearl.slice(0, pearlEnd) + pearl.slice(pearlDestructor, pearlClassEnd) + "\n};\n",
          "jit-hash.inc": extractCppBlock(readSycl("jit-cache.h"), "inline uint64_t hash("),
        });
        compileCpp(executable, [ ...cpp17.O2, "-DMOM_SYCL_HAS_CUDA=1", "-I", path.join(syclRoot, "pearlhash"), source ]);
        const stdout = "PASS actual-source NVRTC lifetime\n";
        const names = [ "Pearl CUBIN", "Pearl forward PTX" ];
        const cases = [
          ...rtcLifetimeCases(false), [ 15, "cache hit loads without creating a program" ],
          [ 16, "non-CUDA device creates no program" ], [ 27, "older-major CUDA driver compiles and loads nothing" ],
          [ 28, "ordinary cache hits require a matching NVRTC major and minor" ],
        ];
        await rtcVariants(t, executable, names, () => cases, stdout);
        for (const [ id, description, variants = 1 ] of [
          [ 21, "architecture-count query failure" ], [ 22, "empty architecture list" ],
          [ 23, "unbounded architecture list" ], [ 24, "architecture query failure" ],
          [ 25, "empty compiler output" ], [ 26, "oversized compiler output" ],
          [ 17, "null A allocation falls back before NVRTC", 2 ], [ 18, "null B allocation falls back before NVRTC", 2 ],
          [ 19, "misaligned A allocation falls back before NVRTC", 2 ], [ 20, "misaligned B allocation falls back before NVRTC", 2 ],
        ]) {
          for (const [ index, name ] of names.slice(0, variants).entries()) {
            await t.test(`${name}: ${description}`, () => expectRun(executable, [ String(index + 1), String(id) ], { stdout }));
          }
        }
        await rtcOwners(t, executable);
      });

      cppTest("Nexa monolithic result clear stays ordered without pre-search wait", (t) => {
        const host = readSycl("nexapow/nexapow.cpp"), library = readSycl("lib-internal.h");
        const finalReturn = "  return static_cast<int>(hits);\n";
        const entry = extractBetween(host, "  state.init_portable();", finalReturn, { inclusiveEnd: true });
        const { fixture, source, executable } = cppFixture(
          t, "mom-nexapow-submission-", "nexapow-submission.cpp", "probe", "submission.cpp");
        writeEnvFlagParser(fixture);
        writeFiles(fixture, {
          "result.inc": extractCppBlock(host, "struct Result {") + ";\n",
          "cleanup.inc": extractBlocks(library, [ "inline void sycl_log_cleanup_exception(",
            "inline void sycl_cleanup_noexcept(", "class MomSyclHostTransferGuard {" ]) + ";\n",
        });
        const clear = "state.queue.memset(state.result, 0, sizeof(Result));";
        assert.ok(entry.includes(clear));
        for (const fixed of [ false, true ]) {
          writeFiles(fixture, {
            "entry.inc": fixed ? entry :
              entry.replace(clear, "sycl_wait_and_throw(state.queue.memset(state.result, 0, sizeof(Result)), state.device);"),
          });
          compileCpp(executable, [ ...cpp17.O0, ...asanFlags, "-I", syclRoot, source ]);
          checkControl(executable, [], !fixed, "PASS actual-source NexaPoW monolithic submission order\n",
            /NexaPoW command order changed/, 5000);
        }
      });

      cppTest("HIPRTC temporary programs release once across source-JIT failures", async (t) => {
        const header = readSycl("hiprtc-api.h");
        const { fixture, source, executable } = cppFixture(t, "mom-hiprtc-program-", "hiprtc-program.cpp", "hiprtc_program");
        const probeConstant = header.split("\n").find(line => line.startsWith("inline constexpr int hip_int8_kernel_probe ="));
        assert.ok(probeConstant);
        const files = {
          "owner.inc": `#include "${path.join(syclRoot, "rtc-program.h")}"\nnamespace mom { using HiprtcProgram = RtcProgram<HiprtcApi, hiprtcProgram>; }\n`,
          "capability.inc": "namespace mom {\n" + probeConstant + "\n" + extractBlocks(header, [
            "inline int hip_int8_kernel(", "inline std::filesystem::path hip_int8_probe_file(",
            "inline std::vector<int> hip_int8_kernel_candidates(", "inline void hip_int8_probe_store(",
            "inline bool hip_queue_architecture(", "inline bool hip_tuning_enabled(", "inline bool hip_load_module(",
            "inline bool hip_gfx12_int8_wmma_supported(", "inline bool hip_int8_kernel_supported(",
          ]) + "}\n",
          "octopus-kernel.inc": extractCppBlock(readSycl("octopus/device.inc"), "static int octopus_hip_kernel("),
          "compile.inc": "namespace mom {\n" + extractCppBlock(header, "inline std::vector<char> compileHipKernel(") + "}\n",
        };
        for (const algorithm of [ "octopus", "walahash" ]) {
          const caller = readSycl(`${algorithm}/amd-wmma.inc`);
          const walk = algorithm === "octopus" ? extractCppBlock(caller, "  bool ensure_walk(") : "";
          files[algorithm + ".inc"] = extractBetween(caller, "struct ", "  bool launch(") + walk + "};\n";
        }
        const pearl = readSycl("pearlhash/hip-jit.inc");
        const pearlEnd = pearl.indexOf("  void launch(");
        assert.ok(pearlEnd > 0);
        files["pearl.inc"] = pearl.slice(0, pearlEnd) + "#endif\n};\n";
        writeFiles(fixture, files);
        compileCpp(executable, [ ...cpp17.O2, "-DMOM_SYCL_HAS_HIP=1", "-I", path.join(syclRoot, "pearlhash"), source ]);
        const diagnostics = (name, id) => {
          if (name === "PearlHash") { return undefined; }
          if (![ 4, 5, 6, 12 ].includes(id)) { return ""; }
          return `${name} HIP kernel compile failed: ${id === 4 ? "fake compiler diagnostic" : ""}\n`;
        };
        const packedRoutes = [
          [ 19, "packed int8 dot architecture keeps the portable route", "packed int8 dot architecture builds the dot4 kernel" ],
          [ 21, "unlisted architecture keeps the portable route",
            "unlisted architecture probes dot8, then builds the accepted dot1 kernel and caches the outcome" ],
          [ 22, "unlisted architecture without dot products keeps the portable route",
            "unlisted architecture refusing both variants keeps the portable route" ],
          [ 23, "cached probe outcome does not affect WalaHash", "cached probe outcome compiles only the accepted variant" ],
        ];
        await rtcVariants(t, executable, [ "Octopus", "WalaHash", "PearlHash" ], name => [
          ...rtcLifetimeCases(true), [ 17, "empty compiler output cannot load a module" ],
          ...packedRoutes.map(([ id, wala, packed ]) => [ id, name === "WalaHash" ? wala : packed ]),
          [ 20, "gfx11 WMMA architecture builds the gfx11 kernel" ],
          ...(name === "PearlHash" ? [[ 18, "oversized compiler output cannot load a module" ]] : []),
        ], "PASS actual-source RTC lifetime\n", diagnostics);
        await rtcOwners(t, executable, [
          [ 15, "optional AMD capability probe failure 15", "PASS capability property failure\n" ],
          [ 16, "optional AMD capability probe failure 16", "PASS capability interop propagation\n" ],
        ]);
        for (const [ arch, route ] of [
          [ "gfx1100", "toom" ], [ "gfx1101:sramecc+", "toom" ], [ "gfx1151", "gfx11" ],
          [ "gfx1102", "fallback" ], [ "gfx1200", "gfx12" ], [ "gfx1201", "gfx12" ],
          [ "gfx1030", "dot1-toom-split" ], [ "gfx1031", "dot1" ],
        ]) {
          await t.test(`Octopus ${arch} walk uses ${route}`, () =>
            expectRun(executable, [ "octopus-walk", arch, route ], { stdout: "PASS Octopus persistent walk selection\n" }));
        }
      });

      cppTest("HIP interop and Octopus submitted faults propagate without fallback", async (t) => {
        const header = readSycl("hiprtc-api.h");
        const octopus = readSycl("octopus/matrix-search.inc"), wmma = readSycl("octopus/amd-wmma.inc");
        const classStart = octopus.indexOf("class OctopusSyclNativeSearch {");
        assert.ok(classStart > 0);
        const { fixture, source, executable } = cppFixture(t, "mom-hip-interop-", "hip-queue-identity.cpp", "hip_queue_identity");
        writeFiles(fixture, {
          "identity.inc": "namespace mom {\n" + extractBlocks(header, [
            "inline void hip_queue_identity(", "inline void hip_queue_device(",
          ]) + "}\n",
          "octopus.inc": octopus.slice(classStart),
          "gemm-context.inc": extractCppBlock(octopus, "struct NativeGemmContext {") + ";\n",
          "wmma-init.inc": extractBetween(wmma, "  bool ensure(", "    hipDeviceProp_t properties{}"),
        });
        compileCpp(executable, [ ...cpp17.O2, "-DMOM_SYCL_HAS_HIP=1", source ]);
        const hipErrors = [[ 1, "InvalidValue" ], [ 3, "NotInitialized" ], [ 4, "Deinitialized" ],
          [ 201, "InvalidContext" ], [ 400, "InvalidHandle" ], [ 709, "ContextIsDestroyed" ], [ 999, "Unknown" ]];
        const interopOperations = [[ 1, "submit" ], [ 2, "native queue" ], [ 3, "interop wait" ]];
        const octopusOperations = [[ 4, "B preparation" ], [ 5, "B preparation wait" ],
          [ 6, "A preparation" ], [ 7, "GEMM launch" ], [ 8, "finish launch" ], [ 9, "completion" ],
          [ 10, "compiler exception" ]];
        const octopusFallbacks = [[ 11, "queue allocation" ], [ 12, "buffer allocation" ],
          [ 13, "compiler/capability absence" ], [ 15, "point-version cache invalidation" ],
          [ 16, "non-HIP device fallback" ]];
        for (const [ target, name ] of [
          [ 5, "Five-plane B follows persistent walk availability at the same points version" ],
          [ 6, "Six-plane B is shared by the gfx11 walk and its fallback" ],
          [ 7, "Six-plane B is used when the persistent walk is disabled" ],
        ]) {
          await t.test(name, () => expectRun(executable, [ String(target), "0", "0" ], {
            stdout: "PASS Octopus B encoding cache\n",
          }));
        }
        const group = probeGroups(t, executable, "PASS actual-source HIP interop/Octopus fault boundary\n");
        for (const [ target, name ] of [ "identity", "device alias", "Octopus search" ].entries()) {
          const compatibility = [
            [ name + " success/cache/pipeline", target, 0, 0 ],
            ...hipErrors.map(([ kind, error ]) => [ `${name} rejects HIP ${error}`, target, 14, kind ]),
          ];
          const operations = target === 2 ? [ ...interopOperations, ...octopusOperations ] : interopOperations;
          const failures = (error, kind) => operations.map(([ stage, operation ]) =>
            [ `${name} ${operation} propagates ${error}`, target, stage, kind ]);
          if (target < 2) {
            const rows = [ ...compatibility, ...exceptionNames.flatMap(failures) ];
            await group(target ? "Device alias" : "HIP identity", rows);
          } else {
            await group("Octopus HIP compatibility", compatibility);
            for (const [ kind, error ] of exceptionNames.entries()) {
              await group(`Octopus submitted faults: ${error}`, failures(error, kind));
            }
          }
        }
        await group("Octopus allocation, cache, and non-HIP fallback",
          octopusFallbacks.map(([ stage, name ]) => [ `Octopus retains ${name} behavior`, 2, stage, 0 ]));
        const pipeline = octopusOperations.filter(([ stage ]) => stage < 10);
        for (const target of [ 3, 4 ]) {
          for (const [ kind, error ] of exceptionNames.entries()) {
            const heading = `Octopus live-owner retirement: ${error}` + (target === 4 ? " with cleanup faults" : "");
            const suffix = " retires pipeline before retry" + (target === 4 ? " despite cleanup faults" : "");
            await group(heading, pipeline.map(([ stage, operation ]) => [ operation + suffix, target, stage, kind ]));
          }
        }
      });

      function reportFixture() {
        const probe = { reject: false, count: 0 };
        const cache = createAlgoParamsReportCache(async () => {
          ++probe.count;
          if (probe.reject) { throw new Error("probe failed"); }
          return { params: {}, stdout: "", stderr: "" };
        });
        return { probe, cache };
      }

      test("algo params probes share identical effective environments only", async () => {
        const { probe, cache } = reportFixture();
        const worker = key => ({ MOM_GPU_BACKEND: "nvidia", MOM_NATIVE_PATH: `runtime/${key}/mom.node`, MOM_SYCL_COMPILER: key });
        const dpcppOctopus = { ...worker("dpcpp"), ONEAPI_DEVICE_SELECTOR: "cuda:gpu" };
        const dpcppEtchash = Object.fromEntries(Object.entries(dpcppOctopus).reverse());
        const acppFishhash = { ...dpcppOctopus, ...worker("acpp-cuda"), ACPP_VISIBILITY_MASK: "cuda" };

        const [ first, second ] = await Promise.all([ cache(dpcppOctopus), cache(dpcppEtchash) ]);
        assert.strictEqual(first, second);
        assert.equal(probe.count, 1);
        await cache(acppFishhash);
        assert.equal(probe.count, 2);

        const { probe: sentinel, cache: envCache } = reportFixture();
        const envWithSentinel = { ...dpcppOctopus, MOM_ALGO_PARAMS_CACHE_SENTINEL: "inherited" };
        const deletedEnvValue = await envCache({ ...envWithSentinel, MOM_ALGO_PARAMS_CACHE_SENTINEL: undefined });
        const emptyEnvValue = await envCache({ ...envWithSentinel, MOM_ALGO_PARAMS_CACHE_SENTINEL: "" });
        assert.notStrictEqual(deletedEnvValue, emptyEnvValue);
        assert.equal(sentinel.count, 2);
      });

      test("algo params probe cache retries rejected probes without duplicating concurrent work", async () => {
        const { probe, cache } = reportFixture();
        probe.reject = true;
        const env = { MOM_ALGO_PARAMS_CACHE_RETRY: "1" };
        const [ first, concurrent ] = [ cache(env), cache({ ...env }) ];
        assert.strictEqual(first, concurrent);
        assert.equal(probe.count, 1);
        await assert.rejects(first, /probe failed/);

        probe.reject = false;
        const retry = cache(env);
        assert.notStrictEqual(retry, first);
        assert.equal(probe.count, 2);
        await retry;
      });

      test("GPU tuning syntax preserves per-device workers and partial overrides", () => {
        assertRows([
          [ "gpu1*[intensity=39612672;workgroup=256]^2,gpu2*[workgroup=128]", "kawpow",
            "gpu1*[intensity=39612672;workgroup=256]^2,gpu2*[workgroup=128]" ],
          [ "gpu1*39612672", "kawpow", "gpu1*[intensity=39612672]" ],
          [ "gpu1*128", "c29", "gpu1*[seed_workgroup=128]" ],
          [ "gpu1*8192", "pearlhash", "gpu1*[m=8192]" ],
          [ "gpu1*176", "zelhash", "gpu1*[slots=176]" ],
          [ "gpu1*1", "zhash", "gpu1*[intensity=1]" ],
          [ "gpu1*1", "equihash192_7", "gpu1*[intensity=1]" ],
          [ "gpu1*1", "c30", "gpu1*[intensity=1]" ],
          [ "gpu1*256", "beamhash3", "gpu1*[workgroup=256]" ],
        ], ([ input, algo, formatted ]) =>
          assert.equal(gpuTuning.formatDeviceList(gpuTuning.parseDeviceList(input, algo)), formatted, `${algo}:${input}`));
        assert.deepEqual(gpuTuning.tuningEnvironment("zelhash", { slots: 176 }), { MOM_ZELHASH_SLOTS: "176" });
        assert.deepEqual(gpuTuning.parseDeviceEntry("cpu*4", "rx/0").tuning, { intensity: 4 });
        assert.throws(() => gpuTuning.validateTuning("fishhash", { intensity: true }), /base-10 integer/);
        assertRows([
          [ "gpu1*2", "zhash", /intensity must be 1/ ],
          [ "gpu1*2", "equihash192_7", /intensity must be 1/ ],
          [ "gpu1*2", "c30", /intensity must be 1/ ],
          [ "gpu1*100", "pearlhash", /m must be a multiple of 32/ ],
          [ "gpu1*20", "beamhash3", /workgroup must be a multiple of 16/ ],
          [ "gpu1*100", "rx/0", /intensity is not supported for rx\/0/ ],
          [ "gpu1*[]", "kawpow", /must not be empty/ ],
          [ "gpu1[intensity=2]", "kawpow", /invalid device entry/ ],
          [ "gpu1*[intensity=2]", "beamhash3", /intensity/ ],
          [ "gpu1*[workgroup=63]", "kawpow", /must be one of/ ],
          [ "gpu1*[intensity=1e3]", "kawpow", /base-10 integer/ ],
          [ "gpu1024", "kawpow", /index must be at most 1023/ ],
          [ "gpu1^9007199254740992", "kawpow", /process count must be at most 1024/ ],
        ], ([ input, algo, pattern ]) =>
          assert.throws(() => gpuTuning.parseDeviceList(input, algo), pattern, `${algo}:${input}`));
        const dagEntry = gpuTuning.parseDeviceList("gpu1*[dag_chunk=0]", "kawpow")[0];
        const cacheEntry = gpuTuning.parseDeviceList("gpu1*[cache_block=0]", "pearlhash")[0];
        assert.ok(dagEntry && cacheEntry);
        assert.deepEqual(dagEntry.tuning, { dag_chunk: 0 });
        assert.deepEqual(cacheEntry.tuning, { cache_block: 0 });
      });

      const formats = (algo, dev) => gpuTuning.autotuneCandidates(
        algo, gpuTuning.parseDeviceEntry(dev, algo)
      ).map(gpuTuning.formatDeviceEntry);

      test("empirical GPU tuning candidates stay bounded around portable heuristics", () => {
        assert.deepEqual(formats("cn/gpu", "gpu1*[intensity=1536]"),
          [ 1536, 768, 1152 ].map(intensity => `gpu1*[intensity=${intensity}]`));
        const autolykos = formats("autolykos2", "gpu2*[intensity=26843520;workgroup=64]^2");
        assert(autolykos.includes("gpu2*[intensity=33554176;workgroup=64]^2"));
        assert(autolykos.includes("gpu2*[intensity=26843520;workgroup=256]^2"));
        assert.deepEqual(formats("autolykos2", "gpu1*[intensity=4294967295;workgroup=64]"), [
          ...[ 4294967295, 2147483392, 3221225216, 4294967040 ].map(value => `gpu1*[intensity=${value};workgroup=64]`),
          ...[ 32, 128, 256 ].map(value => `gpu1*[intensity=4294967295;workgroup=${value}]`),
        ]);
        assert.equal(formats("zelhash", "gpu1*[slots=4480]").length, 1);
        assertRows([ "c30", "equihash192_7", "zhash" ], (algo) =>
          assert.deepEqual(formats(algo, "gpu1*[intensity=1]"), [ "gpu1*[intensity=1]" ]));
        assert(formats("beamhash3", "gpu1*[workgroup=640]")
          .every((dev) => !dev.includes("workgroup=768") && !dev.includes("workgroup=1024")));
        assert.equal(formats("kawpow", "cpu1*8").length, 1);
      });

      test("PearlHash tuning candidates never scale m below its minimum", () => {
        assert.deepEqual(formats("pearlhash", "gpu0*384"), [ "gpu0*[m=384]", "gpu0*[m=192]" ]);
        assert.deepEqual(formats("pearlhash", "gpu0*128"), [ "gpu0*[m=128]" ]);
      });

      testCases([
        [ "empirical tuner selects the fastest candidate after requiring a material baseline gain", 105, 106, 1152 ],
        [ "empirical tuner keeps the heuristic across benchmark noise", 101, 101.9, 1536 ],
      ], async (_t, rate768, rate1152, winner) => {
        const rates = new Map([[ 1536, 100 ], [ 768, rate768 ], [ 1152, rate1152 ]].map(
          ([ intensity, rate ]) => [ `gpu1*[intensity=${intensity}]`, rate ]));
        assert.equal(await tuneCnGpu(rates), `gpu1*[intensity=${winner}]`);
      });

      const pearlWorker = {
        algo: "pearlhash",
        dev: "gpu1",
        pearlhash_base_target: "1",
        pearlhash_n: 131072,
        pearlhash_k: 4096,
        pearlhash_rank: 256,
      };

      testRows("Pearl tuning is applied independently to each native worker job", [
        [ "gpu1*[m=8192;k=2048;rank=128]", 8192, 8192, 2048, 128 ],
        [ "gpu1*[m=16384;n=32768;rank=256]", 16384, 32768, 4096, 256 ],
      ], ([ device, intensity, n, k, rank ]) => {
        const job = { ...pearlWorker };
        tunePearlJob(job, device);
        assert.deepEqual(job, { ...pearlWorker, intensity, pearlhash_n: n, pearlhash_k: k, pearlhash_rank: rank,
          target: "0".repeat(59) + "80000" }, device);
      });

      test("Pearl tuning preserves V3 targets after worker handoff", () => {
        const makeJob = () => ({ ...pearlWorker, intensity: 131072, pearlhash_cert_version: 3 });
        const v3Target = helper.pearlhashTarget("1", 4096, 256, 3);

        const v3 = makeJob();
        tunePearlJob(v3, "gpu1*[m=8192]");
        assert.equal(v3.target, v3Target);

        for (const rank of [ 128, 256 ]) {
          const k = rank * 16;
          const overridden = makeJob();
          tunePearlJob(overridden, `gpu1*[m=8192;k=${k};rank=${rank}]`);
          assertProperties(overridden, { pearlhash_k: k, pearlhash_rank: rank });
          assert.equal(overridden.target, helper.pearlhashTarget("1", k, rank, 3));
        }

        const explicit = makeJob();
        explicit.target = "ab".repeat(32);
        delete explicit.pearlhash_base_target;
        tunePearlJob(explicit, "gpu1*[m=8192;k=4096;rank=256]");
        assert.equal(explicit.target, "ab".repeat(32));

        for (const certVersion of [ 1, 2, 5 ]) {
          const unsupported = makeJob();
          Reflect.set(unsupported, "pearlhash_cert_version", certVersion);
          assert.throws(() => tunePearlJob(unsupported, "gpu1*[m=8192]"), /certificate version/);
        }
        // A V4 job never takes the V3 shape: its rank is 32.
        const v4 = makeJob();
        v4.pearlhash_cert_version = 4;
        assert.throws(() => tunePearlJob(v4, "gpu1*[m=8192]"), /rank must be 32 for V4/);
      });

      test("thread selection preserves algorithm-specific *B shorthand until worker resolution", () => {
        const devices = "gpu1*128^2,gpu2*[workgroup=256]";
        assert.equal(helper.get_dev_threads(devices), 3);
        assert.deepEqual([ 0, 1, 2 ].map(index => helper.get_thread_dev(index, devices)),
          [ "gpu1*128", "gpu1*128", "gpu2*[workgroup=256]" ]);

        const c29 = gpuTuning.parseDeviceEntry(helper.get_thread_dev(0, "gpu1*128^2"), "c29");
        assert.deepEqual(c29.tuning, { seed_workgroup: 128 });
        const job = { algo: "c29", dev: "gpu1" };
        gpuTuning.applyNativeJobTuning(job, c29, "c29");
        assert.deepEqual(job, { algo: "c29", dev: "gpu1", intensity: 1 });
        assert.deepEqual(gpuTuning.tuningEnvironment("c29", c29.tuning), { MOM_C29_SEED_LOCAL_SIZE: "128" });
        assert.deepEqual(gpuTuning.parseDeviceEntry("gpu1*[intensity=1]", "c30").tuning, { intensity: 1 });
        assert.deepEqual(gpuTuning.tuningEnvironment("beamhash3", { workgroup: 256 }), {
          MOM_BEAMHASH3_WORKGROUP: "256",
          MOM_BEAMHASH3_COMPACT_WG: "256",
        });
      });

      testValue("portable Pearl tuning maps generic controls onto relevant vendor kernels",
        assert.deepEqual, () => gpuTuning.tuningEnvironment("pearlhash", { cache_block: 32, tile: "4x2" }), {
          MOM_PEARLHASH_AMD_DP4A_CACHE_BLOCK: "32",
          MOM_PEARLHASH_CU_BLK: "32",
          MOM_PEARLHASH_AMD_DP4A_TILE: "4x2",
        });
    });

  test.describe("Compiler selection, runtime isolation, kernel caching, and launcher policy", { concurrency: false }, () => {
    const bothPlatforms = [ "linux", "win32" ];

    function policyDevices(t, keys) {
      const root = makeAddonTree(t, "mom-policy-", keys);
      const device = MOM_GPU_BACKEND => ({ MOM_GPU_BACKEND, MOM_NATIVE_DIR: root });
      const nv = capability => ({ ...device("nvidia"), MOM_NVIDIA_COMPUTE_CAPABILITY: capability });
      return { root, nv, amd: device("amd"), intel: device("intel"), opencl: device("opencl") };
    }

    function assertSelections(rows) {
      // A row covers the Cartesian product of its algorithm, platform and capability columns.
      for (const [ algorithms, gpu, platforms, expected, sms = null ] of rows) {
        for (const algo of typeof algorithms === "string" ? [ algorithms ] : algorithms) {
          for (const platform of [].concat(platforms)) {
            assertRows([].concat(sms), (sm) =>
              assertFields(policy.selection(algo, gpu, platform, sm), expected, `${algo}/${gpu}/${platform}/${sm}`));
          }
        }
      }
    }

    function assertWorkerEnvs(rows) {
      for (const [ algo, env, platform, requested, expected ] of rows) {
        const actual = policy.workerEnv(algo, { ...env }, platform, requested);
        assertFields(actual, expected, `${algo}/${platform}/${requested}`);
        if (platform === "win32" && Object.hasOwn(expected, "Path")) {
          assert.equal(Object.hasOwn(actual, "PATH"), false);
        }
      }
    }

    test("GPU compiler Markdown selects platform defaults and overrides", () => {
      const pearlNv = { m: 131072, n: 524288, k: 8192, rank: 128 };
      const pearlStd = { m: 131072, n: 131072, k: 2048, rank: 128 };
      assertSelections([
        [[ "etchash", "zhash" ], "intel", "linux", { key: "oneapi", backend: "sycl" }],
        [[ "fishhash", "karlsenhashv2" ], "intel", "linux", { key: "oneapi" }],
        [ "zhash", "intel", "win32", { key: "oneapi" }],
        [ "xelishashv3", "intel", bothPlatforms, { backend: "sycl-native" }],
        [ "cn/gpu", "intel", "linux", { backend: "sycl-opencl" }],
        [ "pearlhash", "intel", "linux", { backend: "sycl-native", pearlhashProfile: pearlStd }],
        [ "pearlhash", "intel", "win32", { pearlhashProfile: pearlStd }],
        [[ "walahash", "octopus" ], "intel", "linux", { backend: "sycl-native" }],
        [[ "autolykos2", "c30" ], "nvidia", bothPlatforms, { key: "acpp-cuda" }],
        [[ "beamhash3", "equihash192_7", "zelhash" ], "nvidia", "linux", { key: "dpcpp" }],
        [ "fishhash", "nvidia", "linux", { key: "acpp-cuda", backend: "sycl-native" }],
        [ "karlsenhashv2", "nvidia", "linux", { key: "acpp-cuda" }],
        [ "zhash", "nvidia", "linux", { key: "acpp-cuda", backend: "sycl" }],
        [ "pearlhash", "nvidia", bothPlatforms, { backend: "native", pearlhashProfile: pearlNv }],
        [[ "octopus", "walahash" ], "nvidia", bothPlatforms, { backend: "sycl-native" }],
        [[ "xelishashv3", "nexapow" ], "nvidia", "linux", { backend: "sycl-native" }],
        [ "c29", "nvidia", "linux", { backend: "sycl" }],
        [ "cn/gpu", "nvidia", "win32", { key: "dpcpp", backend: "sycl-native" }],
        [ "fishhash", "nvidia", "win32", { key: "acpp-cuda" }],
        [[ "beamhash3", "karlsenhashv2", "etchash" ], "nvidia", "win32", { key: "dpcpp" }],
        [ "autolykos2", "amd", "linux", { key: "acpp-hip", backend: "sycl-native" }],
        [[ "beamhash3", "karlsenhashv2" ], "amd", "linux", { key: "acpp-hip" }],
        [ "pearlhash", "amd", bothPlatforms, { key: "acpp-hip", backend: "native", pearlhashProfile: pearlStd }],
        [ "etchash", "amd", "linux", { backend: "sycl" }],
        [ "walahash", "amd", bothPlatforms, { backend: "sycl-native" }],
        [ "etchash", "amd", "win32", { key: "acpp-hip" }],
        [ "etchash", "opencl", "linux", { key: "dpcpp-opencl", backend: "sycl-opencl" }],
        [ "etchash", "opencl", "win32", { key: "dpcpp-opencl" }],
      ]);
    });

    const futureSm = [ 121, 130, 200 ];
    testCases([
      [ "Windows Karlsen compiler policy selects DPC++ only for modern NVIDIA", [
        [ "karlsenhashv2", "nvidia", "win32", { key: "dpcpp", backend: "sycl-native" }, [ 80, 120 ]],
        [ "karlsenhashv2", "nvidia", "win32", { key: "acpp-cuda" }, [ 0, 61, 70, 75 ]],
        [ "karlsenhashv2", "nvidia", "linux", { key: "acpp-cuda" }, 120 ],
        [ "fishhash", "nvidia", "win32", { key: "acpp-cuda" }, 120 ],
        [ "karlsenhashv2", "amd", "win32", { key: "acpp-hip" }],
      ]],
      [ "an NVIDIA GPU newer than every known SM keeps the modern default worker", [
        [ "etchash", "nvidia", bothPlatforms, { key: "dpcpp" }, futureSm ],
        [ "octopus", "nvidia", bothPlatforms, { backend: "sycl-native" }, futureSm ],
        [ "pearlhash", "nvidia", "linux", { backend: "native" }, futureSm ],
      ]],
      [ "the ProgPoW family uses AdaptiveCpp CUDA on every NVIDIA card", [
        [ PROGPOW_ALGOS, "nvidia", bothPlatforms, { key: "acpp-cuda", backend: "sycl-native" },
          [ null, 0, 61, 70, 75, 80, 86, 89, 120, 130 ]],
        [ PROGPOW_ALGOS, "amd", bothPlatforms, { key: "acpp-hip", backend: "sycl-native" }],
        [ PROGPOW_ALGOS, "intel", bothPlatforms, { key: "oneapi", backend: "sycl-native" }],
        [ PROGPOW_ALGOS, "intel_igpu", bothPlatforms, { key: "dpcpp-opencl", backend: "sycl" }],
        [ PROGPOW_ALGOS, "opencl", bothPlatforms, { key: "dpcpp-opencl", backend: "sycl-opencl" }],
      ]],
    ], (_t, rows) => assertSelections(rows));

    test("NVIDIA ProgPoW requires the selected CUDA worker even on modern cards", (t) => {
      t.mock.method(fs, "existsSync", () => false);
      const env = { MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "12.0" };
      assertThrowsEach(algo => policy.workerEnv(algo, env, "linux"), PROGPOW_ALGOS, /Missing acpp-cuda\/mom\.node for nvidia/);
    });

    test("AdaptiveCpp ProgPoW workers keep per-period programs out of the persistent cache", (t) => {
      const { nv, amd, intel } = policyDevices(t, [ "acpp-cuda", "acpp-hip", "oneapi", "dpcpp" ]);
      const nvidia = nv("12.0");
      const cache = "ACPP_RT_NO_JIT_CACHE_POPULATION";
      for (const algo of PROGPOW_ALGOS) {
        assert.equal(policy.workerEnv(algo, nvidia, "linux")[cache], "1", algo);
        assert.equal(policy.workerEnv(algo, amd, "win32")[cache], "1", algo);
        assert.equal(policy.workerEnv(algo, intel, "linux")[cache], undefined, algo);
      }
      assert.equal(policy.workerEnv("kawpow", { ...nvidia, [cache]: "0" }, "win32")[cache], "0");
      const volta = { ...nvidia, MOM_NVIDIA_COMPUTE_CAPABILITY: "7.0" };
      assert.equal(policy.workerEnv("kawpow", volta, "win32")[cache], "1");
      assert.equal(policy.workerEnv("etchash", volta, "linux")[cache], undefined);
      assert.equal(policy.workerEnv("etchash", nvidia, "linux")[cache], undefined);
      assert.equal(policy.workerEnv("etchash", amd, "win32")[cache], undefined);
    });

    test("NVIDIA capability override selects compatibility paths", (t) => {
      assertSelections([
        [ "pearlhash", "nvidia", "linux", { key: "acpp-cuda", backend: "sycl-native" }, 70 ],
        [ "cn/gpu", "nvidia", "win32", { key: "acpp-cuda", backend: "sycl" }, 70 ],
        [ "etchash", "nvidia", "linux", { key: "acpp-cuda" }, 75 ],
        [ "etchash", "nvidia", "linux", { key: "dpcpp" }, 80 ],
        [ "octopus", "nvidia", "linux", { backend: "sycl" }, [ 60, 62 ]],
        [ "octopus", "nvidia", "linux", { key: "acpp-cuda", backend: "sycl-native" }, [ 61, 70 ]],
        [ "octopus", "nvidia", "win32", { backend: "sycl-native" }, 61 ],
        [ "octopus", "nvidia", "linux", { backend: "sycl-native" }, 75 ],
        [ "octopus", "nvidia", "linux", { key: "dpcpp", backend: "sycl-native" }, 80 ],
        [ "xelishashv3", "nvidia", "linux", { backend: "sycl-native" }, [ 75, 80 ]],
        [ "nexapow", "nvidia", "linux", { backend: "sycl" }, [ 70, 75 ]],
        [ "nexapow", "nvidia", "linux", { backend: "sycl-native" }, 80 ],
        [ "walahash", "nvidia", "win32", { backend: "sycl" }, 60 ],
        [ "walahash", "nvidia", "win32", { backend: "sycl-native" }, 61 ],
        [ "walahash", "nvidia", "win32", { key: "dpcpp", backend: "sycl-native" }, 80 ],
        [ "equihash192_7", "nvidia", bothPlatforms, { key: "acpp-cuda", backend: "sycl" }, 86 ],
        [ "equihash192_7", "nvidia", bothPlatforms, { key: "dpcpp" }, 89 ],
        [ "zhash", "nvidia", bothPlatforms, { key: "acpp-cuda" }, 86 ],
      ]);
      const { nv, amd, intel } = policyDevices(t, [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]);
      assertWorkerEnvs([
        [ "pearlhash", nv("7.0"), "linux", "auto", { MOM_SYCL_COMPILER: "acpp-cuda", ACPP_VISIBILITY_MASK: "cuda" }],
        [ "etchash", nv("8.0"), "linux", "auto", { MOM_SYCL_COMPILER: "dpcpp" }],
        [ "nexapow", nv("7.5"), "linux", "auto", { MOM_SYCL_COMPILER: "acpp-cuda", MOM_NEXAPOW_NATIVE: undefined }],
        [ "nexapow", nv("7.0"), "linux", "auto", { MOM_NEXAPOW_NATIVE: undefined }],
        [ "nexapow", nv("8.0"), "linux", "auto", { MOM_SYCL_COMPILER: "dpcpp", MOM_NEXAPOW_NATIVE: undefined }],
        [ "nexapow", nv("8.0"), "linux", "sycl", { MOM_SYCL_COMPILER: "acpp-cuda", MOM_NEXAPOW_NATIVE: undefined }],
        [ "octopus", nv("8.0"), "linux", "auto", { MOM_OCTOPUS_SYCL_NATIVE: "1" }],
        [ "octopus", amd, "linux", "sycl-native", { MOM_OCTOPUS_SYCL_NATIVE: "1" }],
        [ "octopus", nv("8.0"), "linux", "sycl", { MOM_OCTOPUS_SYCL_NATIVE: "0" }],
        [ "xelishashv3", nv("8.0"), "linux", "auto", { MOM_XELISHASHV3_SYCL_NATIVE: "1" }],
        [ "xelishashv3", intel, "linux", "auto", { MOM_XELISHASHV3_SYCL_NATIVE: "1" }],
        [ "xelishashv3", nv("8.0"), "linux", "sycl", { MOM_XELISHASHV3_SYCL_NATIVE: "0" }],
        [ "walahash", intel, "linux", "auto", { MOM_WALAHASH_SYCL_NATIVE: "1" }],
        [ "walahash", intel, "linux", "sycl", { MOM_SYCL_COMPILER: "dpcpp-opencl", MOM_WALAHASH_SYCL_NATIVE: "0" }],
        [ "walahash", amd, "linux", "auto", { MOM_WALAHASH_SYCL_NATIVE: "1" }],
        [ "walahash", nv("8.0"), "win32", "auto", { MOM_SYCL_COMPILER: "dpcpp", MOM_WALAHASH_SYCL_NATIVE: "1" }],
        [ "walahash", nv("8.0"), "win32", "sycl", { MOM_WALAHASH_SYCL_NATIVE: "0" }],
      ]);
    });

    testCases([
      [ "Windows compiler addons live in isolated runtime directories", "win32", "nvidia", "acpp-cuda" ],
      [ "Linux compiler addons also live in isolated runtime directories", "linux", "amd", "acpp-hip" ],
    ], (_t, platform, gpu, adaptive) => {
      assertSelections([
        [ "etchash", "intel", platform, { addon: "oneapi/mom.node" }],
        [ "etchash", "nvidia", platform, { addon: "dpcpp/mom.node" }],
        [ "autolykos2", gpu, platform, { addon: adaptive + "/mom.node" }],
      ]);
      if (platform === "linux") {
        assertSelections([[ "etchash", "opencl", bothPlatforms, { addon: "dpcpp-opencl/mom.node" }]]);
      }
    });

    test("Linux worker environment isolates the selected compiler runtime", (t) => {
      const root = makeAddonTree(t, "mom-policy-", [ "acpp-cuda" ]);
      const env = policy.workerEnv("autolykos2", {
        MOM_GPU_BACKEND: "nvidia", MOM_GPU_INDEX: "2", MOM_NATIVE_DIR: root,
        MOM_NVIDIA_COMPUTE_CAPABILITY: "120",
        LD_LIBRARY_PATH: "/system/lib"
      }, "linux");
      assertFields(env, {
        MOM_SYCL_COMPILER: "acpp-cuda", ACPP_VISIBILITY_MASK: "cuda", CUDA_VISIBLE_DEVICES: "2", MOM_GPU_INDEX: "0",
        MOM_NATIVE_PATH: path.join(root, "acpp-cuda", "mom.node"), MOM_RUNTIME_DIR: path.join(root, "acpp-cuda"),
        LD_LIBRARY_PATH: expectedRuntimePath(root, "acpp-cuda", "/system/lib"),
      });
    });

    const rocmRuntime = [ "libamdhip64.so.7", "libamd_comgr.so.3", "libhsa-runtime64.so.1" ];

    test("coinstalled ROCm versions cannot reproduce the v0.8.0 mixed-runtime crash", linuxOnly, (t) => {
      const root = makeAddonTree(t, "mom-policy-", [ "acpp-hip" ], "native");
      const rocm = path.join(root, "rocm", "core-7.14");
      const rocmBin = path.join(rocm, "bin"), rocmLib = path.join(rocm, "lib");
      const distroRocmLib = path.join(root, "usr-lib-rocm-7.1"), pathBin = path.join(root, "path-bin");
      for (const dir of [ rocmBin, rocmLib, distroRocmLib, pathBin ]) { fs.mkdirSync(dir, { recursive: true }); }
      fs.writeFileSync(path.join(rocmBin, "hipconfig"), "#!/bin/sh\n", { mode: 0o755 });
      fs.symlinkSync(path.join(rocmBin, "hipconfig"), path.join(pathBin, "hipconfig"));
      writeTree(rocmLib, [ ...rocmRuntime, "libhiprtc.so.7", "libhiprtc-builtins.so.7" ], "test");
      const amd = policy.workerEnv("kawpow", {
        MOM_GPU_BACKEND: "amd", MOM_NATIVE_DIR: path.join(root, "native"),
        PATH: pathBin, LD_LIBRARY_PATH: distroRocmLib,
      }, "linux");
      assert.equal(amd.MOM_SYCL_COMPILER, "acpp-hip");
      assert.equal(amd.LD_LIBRARY_PATH,
        expectedRuntimePath(path.join(root, "native"), "acpp-hip", rocmLib, distroRocmLib));

      const incompleteRocm = path.join(root, "incomplete-rocm");
      writeTree(path.join(incompleteRocm, "lib"), [ ...rocmRuntime, "libhiprtc.so.7" ], "test");
      const fallback = policy.workerEnv("kawpow", {
        MOM_GPU_BACKEND: "amd", MOM_NATIVE_DIR: path.join(root, "native"),
        ROCM_PATH: incompleteRocm, PATH: pathBin,
      }, "linux");
      assert.ok(fallback.LD_LIBRARY_PATH?.split(path.delimiter).includes(rocmLib));
      assert.ok(!fallback.LD_LIBRARY_PATH?.split(path.delimiter).includes(path.join(incompleteRocm, "lib")));
    });

    test("vendor toolkit paths remain scoped to their matching Linux worker", linuxOnly, (t) => {
      const root = makeAddonTree(t, "mom-policy-", [ "acpp-cuda", "oneapi", "dpcpp-opencl" ], "native");
      const cuda = path.join(root, "cuda"), rocm = path.join(root, "rocm");
      writeFile(path.join(cuda, "lib64", "libnvrtc.so.12"), "test");
      writeTree(path.join(rocm, "lib"), rocmRuntime, "test");
      const nativeDirRoot = path.join(root, "native");
      for (const key of [ "CUDA_PATH", "CUDA_HOME" ]) {
        const nvidia = policy.workerEnv("autolykos2", {
          MOM_GPU_BACKEND: "nvidia", MOM_NATIVE_DIR: nativeDirRoot, [key]: cuda,
        }, "linux");
        assert.equal(nvidia.MOM_SYCL_COMPILER, "acpp-cuda");
        assert.ok(nvidia.LD_LIBRARY_PATH?.split(path.delimiter).includes(path.join(cuda, "lib64")), key);
      }
      for (const backend of [ "intel", "opencl" ]) {
        const worker = policy.workerEnv("etchash", {
          MOM_GPU_BACKEND: backend, MOM_NATIVE_DIR: nativeDirRoot, ROCM_PATH: rocm, CUDA_PATH: cuda,
        }, "linux");
        assert.ok(!worker.LD_LIBRARY_PATH?.includes(path.join(rocm, "lib")));
        assert.ok(!worker.LD_LIBRARY_PATH?.includes(path.join(cuda, "lib64")));
      }
    });

    test("SYCL workers persist kernels and preserve cache controls", (t) => {
      const root = makeAddonTree(t, "mom-policy-cache-", [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-hip" ]);
      const localBuild = path.resolve(repoRoot, "build", "win");
      const exists = fs.existsSync;
      let developmentBuild = false;
      t.mock.method(fs, "existsSync", (file) =>
        String(file) === localBuild ? developmentBuild : exists(file));
      function checkCacheOverride(algo, env, platform, directory, expected) {
        const custom = { ...env, SYCL_CACHE_PERSISTENT: "0", SYCL_CACHE_DIR: directory };
        const overridden = { ...custom, ...policy.workerEnv(algo, custom, platform) };
        assertProperties(overridden, { SYCL_CACHE_PERSISTENT: "0", SYCL_CACHE_DIR: expected });
      }

      for (const platform of bothPlatforms) {
        for (const gpu of [ "intel", "nvidia", "opencl" ]) {
          const env = { MOM_NATIVE_DIR: root, MOM_GPU_BACKEND: gpu,
            MOM_NVIDIA_COMPUTE_CAPABILITY: "100", LOCALAPPDATA: "C:\\Users\\test\\AppData\\Local" };
          const defaults = policy.workerEnv("etchash", env, platform);
          assert.equal(defaults["SYCL_CACHE_PERSISTENT"], "1");
          assert.equal(defaults["SYCL_CACHE_DIR"], platform === "win32" && gpu === "intel"
            ? path.join(env.LOCALAPPDATA, "mom-sycl-cache", "oneapi", "etchash") : undefined);
          checkCacheOverride("etchash", env, platform, "custom-cache", platform === "win32" && gpu === "intel"
            ? path.join("custom-cache", "oneapi", "etchash") : "custom-cache");
        }
      }
      const windowsIntel = { MOM_NATIVE_DIR: root, MOM_GPU_BACKEND: "intel",
        LOCALAPPDATA: "C:\\Users\\test\\AppData\\Local" };
      assertRows([ "walahash", "xelishashv3" ], (algo) =>
        assert.equal(policy.workerEnv(algo, windowsIntel, "win32")["SYCL_CACHE_DIR"],
          path.join(windowsIntel.LOCALAPPDATA, "mom-sycl-cache", "oneapi", algo)));
      developmentBuild = true;
      const env = { MOM_NATIVE_DIR: root, MOM_GPU_BACKEND: "intel" };
      assert.equal(policy.workerEnv("nexapow", env, "win32")["SYCL_CACHE_DIR"],
        path.join(localBuild, ".sycl-cache", "oneapi", "nexapow"));
      checkCacheOverride("nexapow", env, "win32", "retained-cache", path.join("retained-cache", "oneapi", "nexapow"));
      assert.equal(policy.workerEnv("etchash", { ...env, MOM_GPU_BACKEND: "amd" }, "win32")["SYCL_CACHE_PERSISTENT"],
        undefined);
    });

    test("Windows worker environment puts only the selected compiler runtime first", (t) => {
      const root = makeAddonTree(t, "mom-policy-", [ "acpp-hip" ]);
      const env = policy.workerEnv("pearlhash", {
        MOM_GPU_BACKEND: "amd", MOM_GPU_INDEX: "3", MOM_NATIVE_DIR: root,
        Path: "C:\\Windows\\System32", ROCM_PATH: "C:\\ROCm", CUDA_PATH: "C:\\CUDA",
      }, "win32");
      assertFields(env, {
        MOM_SYCL_COMPILER: "acpp-hip", ACPP_VISIBILITY_MASK: "hip", HIP_VISIBLE_DEVICES: "3", MOM_GPU_INDEX: "0",
        MOM_RUNTIME_DIR: path.join(root, "acpp-hip"), Path: expectedRuntimePath(root, "acpp-hip", "C:\\Windows\\System32"),
      });
      assert.equal(Object.hasOwn(env, "PATH"), false);
      // An inherited "PATH" (Git Bash, MSYS) keeps its spelling even when the environment, like Windows
      // process.env, also answers for "Path": a second key would sit beside the inherited one.
      const inherited = new Proxy({ MOM_GPU_BACKEND: "amd", MOM_NATIVE_DIR: root, PATH: "C:\\Windows" }, {
        getOwnPropertyDescriptor: (target, name) => Reflect.getOwnPropertyDescriptor(target,
          typeof name === "string" && name.toLowerCase() === "path" ? "PATH" : name),
      });
      const upper = policy.workerEnv("pearlhash", inherited, "win32");
      assert.equal(upper["PATH"], expectedRuntimePath(root, "acpp-hip", "C:\\Windows"));
      assert.equal(Object.hasOwn(upper, "Path"), false);
    });

    testValue("explicit native addon path overrides compiler policy",
      assert.deepEqual, () => policy.workerEnv("etchash", {
        MOM_GPU_BACKEND: "amd",
        MOM_NATIVE_PATH: "C:\\custom\\mom.node",
      }, "win32"), {});

    test("Windows portable workers share oneAPI SYCL without crossing into nightly runtimes", (t) => {
      const root = makeAddonTree(t, "mom-runtime-cohort-", [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-hip" ]);
      fs.writeFileSync(path.join(root, "oneapi", "sycl9.dll"), "matching-oneapi");
      fs.writeFileSync(path.join(root, "dpcpp", "sycl9.dll"), "poisoned-nightly");
      const inheritedPath = path.join(root, "dpcpp");
      const base = { MOM_NATIVE_DIR: root, Path: inheritedPath, UR_ADAPTERS_FORCE_LOAD: "caller-adapter",
        OCL_ICD_FILENAMES: "caller-icd", SYCL_CACHE_PERSISTENT: "0" };
      const portable = { ...base, ...policy.workerEnv("etchash", {
        ...base, MOM_GPU_BACKEND: "opencl", MOM_OPENCL_DEVICE_TYPE: "cpu",
      }, "win32") };
      const portablePath = portable["Path"];
      assert.ok(portablePath);
      const sycl = portablePath.split(path.delimiter).map(dir => path.join(dir, "sycl9.dll")).find(fs.existsSync);
      assert.equal(sycl, path.join(root, "oneapi", "sycl9.dll"));
      assert.ok(sycl);
      assert.equal(fs.readFileSync(sycl, "utf8"), "matching-oneapi");
      assert.equal(portablePath.split(path.delimiter).at(-1), inheritedPath);
      assert.equal(portable.UR_ADAPTERS_FORCE_LOAD, base.UR_ADAPTERS_FORCE_LOAD);
      assertProperties(portable, { OCL_ICD_FILENAMES: base.OCL_ICD_FILENAMES, SYCL_CACHE_PERSISTENT: "0" });
      assert.deepEqual(policy.workerEnv("etchash", { ...base, MOM_GPU_BACKEND: "opencl",
        MOM_NATIVE_PATH: "caller-addon" }, "win32"), {});
      for (const [ gpu, key ] of [[ "nvidia", "dpcpp" ], [ "amd", "acpp-hip" ]]) {
        const vendor = policy.workerEnv("etchash", { ...base, MOM_GPU_BACKEND: gpu,
          MOM_NVIDIA_COMPUTE_CAPABILITY: "90", MOM_GPU_INDEX: "2" }, "win32");
        assert.equal(vendor.MOM_RUNTIME_DIR, path.join(root, key));
        assert.equal(vendor["Path"], expectedRuntimePath(root, key, inheritedPath));
      }
      const linux = policy.workerEnv("etchash", { MOM_NATIVE_DIR: root, MOM_GPU_BACKEND: "opencl",
        LD_LIBRARY_PATH: "caller-linux" }, "linux");
      assert.equal(linux.LD_LIBRARY_PATH,
        expectedRuntimePath(root, "dpcpp-opencl", path.join(root, "dpcpp"), "caller-linux"));
    });

    test("OpenCL helper selects the portable addon despite an inherited native override", (
      t,
    ) => {
      const root = makeAddonTree(t, "mom-opencl-policy-", [ "acpp-cuda", "dpcpp-opencl" ]);
      const candidate = path.join(root, "acpp-cuda", "mom.node");
      const portable = path.join(root, "dpcpp-opencl", "mom.node");
      withEnv({ MOM_NATIVE_DIR: root, MOM_NATIVE_PATH: candidate }, () => {
        const env = openclSyclEnv("cpu");
        assertProperties(env, { MOM_SYCL_COMPILER: "dpcpp-opencl", MOM_NATIVE_PATH: portable });
        assert.notEqual(env["MOM_NATIVE_PATH"], candidate);
        assert.equal(env["ONEAPI_DEVICE_SELECTOR"], "opencl:cpu");

        fs.rmSync(path.dirname(portable), { recursive: true });
        t.mock.method(fs, "existsSync", () => false);
        assert.throws(() => openclSyclEnv("cpu"), /Missing dpcpp-opencl\/mom\.node/);
      });
    });

    test("launcher default native path does not disable per-algorithm policy", (t) => {
      const root = makeAddonTree(t, "mom-policy-", [ "acpp-cuda" ]);
      const launcher = path.join(root, "dpcpp", "mom.node");
      assertWorkerEnvs([[ "autolykos2", {
        MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "120", MOM_NATIVE_DIR: root,
        MOM_NATIVE_PATH: launcher, MOM_NATIVE_PATH_LAUNCHER_DEFAULT: launcher,
      }, "linux", "auto", { MOM_SYCL_COMPILER: "acpp-cuda", MOM_NATIVE_PATH: path.join(root, "acpp-cuda", "mom.node") }]]);
    });

    test("the default worker receives the Octopus backend when the selected addon is missing", (t) => {
      t.mock.method(fs, "existsSync", () => false);
      const env = { MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "8.6" };
      assertFields(policy.workerEnv("octopus", env, "linux"), {
        MOM_OCTOPUS_SYCL_NATIVE: "1", MOM_SYCL_COMPILER: undefined, ONEAPI_DEVICE_SELECTOR: undefined,
      });
      assert.equal(policy.workerEnv("octopus", env, "linux", "sycl").MOM_OCTOPUS_SYCL_NATIVE, "0");
      assert.throws(() => policy.workerEnv("octopus", { ...env, MOM_COMPILER_POLICY_STRICT: "1" }, "linux"),
        /Missing dpcpp\/mom.node/);
    });

    test("compiler workers select the backend matching their artifact", (t) => {
      const { root, nv, amd, intel, opencl } = policyDevices(t, [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-hip" ]);
      const nvidia = nv("8.0");
      const intelIndex4 = { ...intel, MOM_GPU_INDEX: "4" };
      const intelWin = { ...intel, Path: "C:\\Windows" };
      const winPath = { Path: "C:\\Windows\\System32" };
      const openclCpu = { ...opencl, MOM_OPENCL_DEVICE_TYPE: "cpu" };
      const levelZero = { ONEAPI_DEVICE_SELECTOR: "level_zero:gpu" };
      const relaxedLevelZero = { ...levelZero, UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS: "1" };
      const openclGpu = { ONEAPI_DEVICE_SELECTOR: "opencl:gpu" };
      assertWorkerEnvs([
        [ "etchash", nvidia, "linux", "auto", { ONEAPI_DEVICE_SELECTOR: "cuda:gpu" }],
        [ "etchash", { ...nvidia, MOM_GPU_INDEX: "2" }, "linux", "auto", { ONEAPI_DEVICE_SELECTOR: "cuda:0" }],
        [ "etchash", amd, "linux", "auto", { ACPP_VISIBILITY_MASK: "hip", RenderCompressedBuffersEnabled: undefined }],
        [ "etchash", { ...amd, MOM_GPU_INDEX: "1" }, "linux", "auto", { HIP_VISIBLE_DEVICES: "1" }],
        [ "autolykos2", amd, "linux", "auto", { ACPP_VISIBILITY_MASK: "hip" }],
        [ "etchash", intelIndex4, "linux", "auto", relaxedLevelZero ],
        [ "etchash", intel, "linux", "auto", levelZero ],
        [ "cn/gpu", intel, "linux", "auto", openclGpu ],
        [ "__control__", intel, "linux", "auto", { ...levelZero, NEO_FP64_EMULATION: undefined }],
        [ "cn/gpu", intel, "linux", "sycl-l0", levelZero ],
        [ "karlsenhashv2", intelIndex4, "linux", "auto", relaxedLevelZero ],
        [ "etchash", { ...intel, UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS: "0" }, "linux", "auto",
          { UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS: "0" }],
        // Random-table algorithms disable Intel device-memory compression; HooHash enables Linux FP64 emulation.
        [ "xelishashv3", intel, "linux", "auto",
          { NEOReadDebugKeys: "1", RenderCompressedBuffersEnabled: "0", MOM_INTEL_UNCOMPRESSED: undefined }],
        [ "zhash", intel, "linux", "auto", { RenderCompressedBuffersEnabled: undefined, NEO_FP64_EMULATION: undefined }],
        [ "hoohash", intel, "linux", "auto", { NEO_FP64_EMULATION: "1" }],
        [ "hoohash", { ...intel, NEO_FP64_EMULATION: "0" }, "linux", "auto", { NEO_FP64_EMULATION: undefined }],
        [ "hoohash", intelWin, "win32", "auto", { NEO_FP64_EMULATION: undefined }],
        [ "hoohash", amd, "linux", "auto", { NEO_FP64_EMULATION: undefined }],
        [ "xelishashv3", { ...intel, RenderCompressedBuffersEnabled: "1" }, "linux", "auto",
          { RenderCompressedBuffersEnabled: undefined }],
        [ "xelishashv3", intelWin, "win32", "auto",
          { RenderCompressedBuffersEnabled: undefined, MOM_INTEL_UNCOMPRESSED: "1" }],
        [ "xelishashv3", { ...intelWin, MOM_INTEL_UNCOMPRESSED: "0" }, "win32", "auto", { MOM_INTEL_UNCOMPRESSED: "0" }],
        [ "zhash", intelWin, "win32", "auto", { MOM_INTEL_UNCOMPRESSED: undefined }],
        [ "etchash", { ...intel, ...winPath }, "win32", "auto", relaxedLevelZero ],
        [ "__control__", { ...intel, ...winPath }, "win32", "auto", levelZero ],
        [ "etchash", { ...openclCpu, ...winPath }, "win32", "auto", {
          ONEAPI_DEVICE_SELECTOR: "opencl:cpu",
          Path: expectedRuntimePath(root, "dpcpp-opencl", path.join(root, "oneapi"), "C:\\Windows\\System32"),
        }],
        [ "etchash", opencl, "linux", "auto", {
          MOM_SYCL_COMPILER: "dpcpp-opencl", ONEAPI_DEVICE_SELECTOR: "opencl:gpu",
          LD_LIBRARY_PATH: expectedRuntimePath(root, "dpcpp-opencl", path.join(root, "dpcpp")),
        }],
        [ "etchash", { ...opencl, MOM_GPU_INDEX: "6" }, "linux", "auto", openclGpu ],
        [ "etchash", openclCpu, "linux", "auto", { ONEAPI_DEVICE_SELECTOR: "opencl:cpu" }],
        [ "pearlhash", intel, "linux", "sycl-l0", { MOM_SYCL_COMPILER: "dpcpp-opencl", ...levelZero }],
        [ "pearlhash", intel, "linux", "sycl-opencl", { MOM_SYCL_COMPILER: "dpcpp-opencl", ...openclGpu }],
        [ "pearlhash", intel, "linux", "sycl", levelZero ],
        [ "etchash", opencl, "linux", "sycl-opencl", openclGpu ],
      ]);
      assert.throws(() => policy.validateBackend("unknown"), /Invalid GPU backend/);
      assertRows([
        [{ MOM_GPU_BACKEND: "amd" }, "sycl-l0", /incompatible/ ],
        [{ MOM_GPU_BACKEND: "opencl", MOM_OPENCL_DEVICE_TYPE: "accelerator" }, "auto", /Invalid MOM_OPENCL_DEVICE_TYPE/ ],
        [{ MOM_GPU_BACKEND: "intel", MOM_GPU_INDEX: "not-a-number" }, "auto", /Invalid MOM_GPU_INDEX/ ],
        [{ MOM_GPU_BACKEND: "intel", MOM_GPU_INDEX: "1024" }, "auto", /Invalid MOM_GPU_INDEX/ ],
        [{ MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "9".repeat(400) }, "auto",
          /Invalid MOM_NVIDIA_COMPUTE_CAPABILITY/ ],
      ], ([ extra, requested, pattern ]) =>
        assert.throws(() => policy.workerEnv("etchash", { MOM_NATIVE_DIR: root, ...extra }, "linux", requested), pattern));
    });
  });

  test.describe("Intel discrete and integrated compiler policy", { concurrency: false }, () => {
    function portableFixture(t) {
      const root = tempDir(t, "mom-igpu-policy-");
      writeFile(path.join(root, "dpcpp-opencl", "mom.node"), "test");
      return { MOM_GPU_BACKEND: "intel_igpu", MOM_NATIVE_DIR: root };
    }

    test("Intel cohorts are exact case-insensitive environment values", () => {
      assert.equal(policy.gpuFromEnv({ MOM_GPU_BACKEND: "InTeL_iGpU" }), "intel_igpu");
      assert.equal(policy.gpuFromEnv({ MOM_GPU_BACKEND: "INTEL" }), "intel");
      for (const value of [ "intel_igpu-extra", "intel-extra", "igpu", "intel_igpu " ]) {
        assert.equal(policy.gpuFromEnv({ MOM_GPU_BACKEND: value }), "");
        assert.equal(policyModule.selection("etchash", value, "linux"), null);
      }
    });

    test("integrated jobs resolve auto to portable SYCL without discrete Pearl tuning", () => {
      const api = testJobApi({ MOM_GPU_BACKEND: "INTEL_IGPU" });
      assert.equal(api.jobBackend("pearlhash"), "sycl");
      assert.equal(api.jobBackend("walahash"), "sycl");
      assert.equal(policy.selection("pearlhash", "intel_igpu").pearlhashProfile, null);
    });

    fixtureTest("integrated discovery and clones replace an explicitly pinned discrete worker", portableFixture, async (fixture, t) => {
      const pinned = path.join(fixture.MOM_NATIVE_DIR, "oneapi", "mom.node");
      const previous = { ...process.env };
      Object.assign(process.env, fixture, { MOM_GPU_BACKEND: "intel", MOM_NATIVE_PATH: pinned });
      t.after(() => {
        for (const key of Object.keys(process.env)) {
          if (!Object.hasOwn(previous, key)) { delete process.env[key]; }
        }
        Object.assign(process.env, previous);
      });
      const minerCommand = require("./common/miner-command");
      let probes = 0;
      const portable = path.join(fixture.MOM_NATIVE_DIR, "dpcpp-opencl", "mom.node");
      t.mock.method(minerCommand, "getGpuDevices", async (vendor, options = {}) => {
        ++probes;
        assert.equal(vendor, "intel_igpu");
        assert.equal(options.integrated, true);
        const key = JSON.parse(minerCommand.gpuDeviceDiscoveryKey(vendor, options));
        assertFields(Object.fromEntries(JSON.parse(key[0])), {
          MOM_NATIVE_PATH: portable, MOM_GPU_BACKEND: "intel_igpu", ONEAPI_DEVICE_SELECTOR: "level_zero:gpu",
        });
        return { skipped: false, devices: [], params: {}};
      });
      // Reload only the test helper so its destructured probe uses the stub, while its actual
      // discovery/environment policy remains intact and cannot launch a native miner.
      const matrixPath = require.resolve("./common/gpu-test-matrix");
      const cachedMatrix = require.cache[matrixPath];
      delete require.cache[matrixPath];
      t.after(() => {
        if (cachedMatrix) { require.cache[matrixPath] = cachedMatrix; } else { delete require.cache[matrixPath]; }
      });
      const discovery = require("./common/gpu-test-matrix").sharedDiscovery();
      await discovery.intelIntegrated("walahash", "sycl");
      assert.equal(probes, 1);
      const vector = hashTests.find(({ job }) => job.algo === "walahash");
      assert.ok(vector);
      const clone = cloneForIntelIntegrated(vector, "gpu2", "sycl");
      assertFields(policy.workerEnv("walahash", { ...process.env, ...clone.env }), {
        MOM_NATIVE_PATH: portable, MOM_SYCL_COMPILER: "dpcpp-opencl", MOM_WALAHASH_SYCL_NATIVE: "0",
      });
    });

    for (const platform of [ "linux", "win32" ]) {
      test(`${platform} integrated algorithms and control use standards-only policy`, () => {
        assertRows([ "__control__", "cn/gpu", "pearlhash", "walahash", "octopus",
          "xelishashv3", "kawpow", "zhash" ], (algo) =>
          assert.deepEqual(policy.selection(algo, "INTEL_IGPU", platform), {
            key: "dpcpp-opencl", addon: "dpcpp-opencl/mom.node", backend: "sycl",
            pearlhashProfile: null,
          }));
        assert.equal(policy.selection("walahash", "intel", platform).backend, "sycl-native");
        assert.equal(policy.selection("__control__", "intel", platform).key, "oneapi");
      });

      test(`${platform} integrated control selects Level Zero without remapping native cohort`, (t) => {
        const base = { ...portableFixture(t), MOM_GPU_BACKEND: "InTeL_iGpU", MOM_GPU_INDEX: "2" };
        const env = { ...base, ...policy.workerEnv("__control__", base, platform) };
        const portable = { MOM_SYCL_COMPILER: "dpcpp-opencl",
          MOM_NATIVE_PATH: path.join(base.MOM_NATIVE_DIR, "dpcpp-opencl", "mom.node") };
        assertFields(env, { ...portable, ONEAPI_DEVICE_SELECTOR: "level_zero:gpu", MOM_GPU_BACKEND: "InTeL_iGpU",
          MOM_GPU_INDEX: "2", UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS: undefined });
        const worker = policy.workerEnv("walahash", { ...env, MOM_NATIVE_PATH_LAUNCHER_DEFAULT: env.MOM_NATIVE_PATH }, platform);
        assertFields(worker, { ...portable, MOM_WALAHASH_SYCL_NATIVE: "0" });
      });

      fixtureTest(`${platform} integrated workers preserve explicit portable transports`, portableFixture, (base) => {
        for (const backend of [ "sycl", "sycl-l0", "sycl-opencl" ]) {
          const env = policy.workerEnv("pearlhash", base, platform, backend);
          assert.equal(env.MOM_SYCL_COMPILER, "dpcpp-opencl");
          assert.equal(env.ONEAPI_DEVICE_SELECTOR, backend === "sycl-opencl" ? "opencl:gpu" : "level_zero:gpu");
        }
      });

      fixtureTest(`${platform} integrated workers disable inherited tuned kernel switches`, portableFixture, (base) => {
        for (const [ algo, variable ] of [[ "octopus", "MOM_OCTOPUS_SYCL_NATIVE" ],
          [ "walahash", "MOM_WALAHASH_SYCL_NATIVE" ],
          [ "xelishashv3", "MOM_XELISHASHV3_SYCL_NATIVE" ]]) {
          assert.ok(algo && variable);
          const env = { ...base, [variable]: "1", ...policy.workerEnv(algo, base, platform) };
          assert.equal(env[variable], "0");
        }
      });

      test(`${platform} integrated workers keep compiler runtime and cache isolation`, (t) => {
        const base = { ...portableFixture(t), Path: "system-path", LD_LIBRARY_PATH: "system-libs",
          SYCL_CACHE_DIR: "cache-root" };
        const env = policy.workerEnv("walahash", base, platform);
        const root = base.MOM_NATIVE_DIR;
        const runtime = path.join(root, platform === "win32" ? "oneapi" : "dpcpp");
        assert.equal(env["SYCL_CACHE_PERSISTENT"], "1");
        if (platform === "win32") {
          assert.equal(env["Path"], expectedRuntimePath(root, "dpcpp-opencl", runtime, "system-path"));
          assert.equal(Object.hasOwn(env, "PATH"), false);
          assert.equal(env["SYCL_CACHE_DIR"], path.join("cache-root", "dpcpp-opencl", "walahash"));
          assert.notEqual(env["SYCL_CACHE_DIR"], policy.workerEnv("xelishashv3", base, platform)["SYCL_CACHE_DIR"]);
        } else {
          assert.equal(env.LD_LIBRARY_PATH, expectedRuntimePath(root, "dpcpp-opencl", runtime, "system-libs"));
          assert.equal(env["SYCL_CACHE_DIR"], undefined);
        }
      });

      test(`${platform} integrated policy never falls back to a missing portable artifact`, (t) => {
        t.mock.method(fs, "existsSync", () => false);
        const worker = (algo, env) => policy.workerEnv(algo, { MOM_GPU_BACKEND: "intel_igpu", ...env }, platform);
        assert.throws(() => worker("__control__", { MOM_COMPILER_POLICY_STRICT: "1" }),
          /Missing dpcpp-opencl\/mom.node for intel_igpu\/__control__/);
        assert.throws(() => worker("walahash"), /Missing dpcpp-opencl\/mom.node for intel_igpu\/walahash/);
        assert.throws(() => worker("etchash", { MOM_GPU_INDEX: "1024" }), /Invalid MOM_GPU_INDEX/);
      });
    }
  });

  test.describe("Submitted faults, upload ownership, and cache readiness", { concurrency: false }, () => {
    // Compile a clean copy of every fragment for each control so one mutation cannot mask another.
    async function checkFragments(t, fixture, files, compile, stdout, rows, options = {}) {
      for (const [ name, stderr, file, from, to ] of rows) {
        await t.test(name, () => {
          const fragments = { ...files };
          if (file) { fragments[file] = mutate(files[file], from, to); }
          writeFiles(fixture, fragments);
          expectRun(compile(), [], { ...options, status: stderr ? 1 : 0, stdout: stderr ? undefined : stdout, stderr });
        });
      }
    }

    cppTest("PearlHash compact inputs preserve legacy bytes and immutable cached proofs", async (t) => {
      const matrix = readSycl("pearlhash/matrix.inc"), host = readSycl("pearlhash/pearlhash.cpp");
      const proofHost = readSycl("pearlhash/host.inc");
      const fixture = plainTempDir(t, "mom-pearl-inputs-");
      const generator = extractCppBlock(matrix, "static inline int8_t gv(");
      const assignment = "  b.seed_prefix_inputs = compact_mode && b.positive_inputs;\n";
      assert.equal(host.split(assignment).length, 2);
      const bound = "(uint64_t(m) + uint64_t(n)) * uint64_t(k) <= (uint64_t{1} << 32)";
      assert.equal(proofHost.split(bound).length, 2);
      const gate = "positive_inputs && seed_prefix_inputs";
      const compile = () => buildNative(fixture, "pearlhash-input-modes", {
        flags: [ "-std=c++17", "-O2", ...cppWarnings, "-Wno-unused-function" ], timeout: 30000,
      });
      await checkFragments(t, fixture, {
        "bounds.inc": extractBlocks(matrix, [ "static size_t checked_elements(", "static size_t checked_chunk_count(" ]),
        "gv.inc": generator, "select.inc": assignment, "host.inc": proofHost,
      }, compile, /PEARL_INPUT_MODES_PASS/u, [
        [ "actual generator and proof cache" ],
        [ "prefix cannot replace legacy input streams", /legacy generator changed/u,
          "gv.inc", gate, "positive_inputs && (seed_prefix_inputs || true)" ],
        [ "prefix cannot escape the positive-input gate", /prefix escaped positive gate/u,
          "gv.inc", gate, "positive_inputs || seed_prefix_inputs" ],
        [ "fallback must clear a stale prefix mode", /stale seed-prefix mode/u, "select.inc",
          "compact_mode && b.positive_inputs", "compact_mode ? b.positive_inputs : b.seed_prefix_inputs" ],
        [ "constant leaf fill must retain wrapped raw indices", /compact leaf bytes/u, "host.inc", bound, "true" ],
      ], { timeout: 30000, env: { ...process.env, MOM_TEST_EXPORT_PROOFS: "" }});
    });

    cppTest("PearlHash positive-input gate admits bounded native routes and pair mode rejects signed bytes", (t) => {
      const production = readSycl("pearlhash/pearlhash.cpp");
      const gate = extractCppBlock(production, "static bool pearlhash_positive_inputs(");
      const pairGuard = production.match(/if \(pair_dist8 && !b\.positive_inputs\)\s*throw [^;]+;/u)?.[0];
      assert.ok(pairGuard, "unsigned CUDA MMA must reject incompatible producer bytes");
      runProbe(plainTempDir(t, "mom-pearlhash-positive-gate-"), "positive_gate",
        `#define MOM_TEST_CUSTOM_DEVICE
#include "fault-harness.h"
namespace sycl {
struct device {
  std::uint32_t metadata_; bool gpu_;
  bool is_gpu() const { return gpu_; }
};
}
${gate}
static bool rejects_pair(bool pair_dist8, bool positive) {
  struct { bool positive_inputs; } b{positive};
  try { ${pairGuard} } catch (const std::string&) { return true; }
  return false;
}
struct Case { const char* name; std::uint32_t vendor; bool gpu; bool native; int k; bool expected; };
int main() {
  const Case cases[] = {
    {"AMD AdaptiveCpp vendor metadata 0x1022", 0x1022u, true, true, 2048, true},
    {"AMD AdaptiveCpp vendor metadata decimal 1022", 1022u, true, true, 2048, true},
    {"NVIDIA native", 0x10deu, true, true, 8192, true},
    {"F16/portable native=false", 0x10deu, true, false, 8192, false},
    {"CPU", 0x1002u, false, true, 2048, false},
    {"Intel route not admitted", 0x8086u, true, false, 2048, false},
    {"unknown trusted native route", 0x1u, true, true, 2048, true},
    {"route not admitted", 0x10deu, true, false, 2048, false},
    {"zero K", 0x10deu, true, true, 0, false},
    {"aligned signed-bound control", 0x10deu, true, true, 133120, true},
    {"exact signed-bound edge", 0x10deu, true, true, 133144, true},
    {"exact signed-bound overflow", 0x10deu, true, true, 133145, false},
    {"aligned signed-bound overflow control", 0x10deu, true, true, 133184, false},
    {"negative K", 0x10deu, true, true, -1, false},
  };
  for (const Case& c : cases) {
    if (pearlhash_positive_inputs(sycl::device{c.vendor, c.gpu}, c.native, c.k) != c.expected) {
      std::fprintf(stderr, "gate mismatch: %s\\n", c.name);
      return 1;
    }
  }
  for (const bool pair : {false, true})
    for (const bool positive : {false, true})
      if (rejects_pair(pair, positive) != (pair && !positive)) return 1;
  std::puts("PASS actual-source PearlHash positive gate");
}
`, { timeout: 5000, stdout: "PASS actual-source PearlHash positive gate\n" });
    });

    function pearlProbe(name, harness, file, signature, stdout) {
      cppTest(name, t => {
        const fixture = plainTempDir(t, `mom-pearl-${harness}-`);
        writeFiles(fixture, { [harness + ".inc"]: extractCppBlock(readSycl("pearlhash/" + file), signature) });
        expectRun(buildNative(fixture, "pearlhash-" + harness), [], { stdout });
      });
    }

    pearlProbe("PearlHash HIP shape admission supports bounded row slices", "hip-shape", "hip-jit.inc",
      "  static bool supports_shape(const int", /supports bounded row slices/);

    cppTest("PearlHash CUDA cache swizzles cover each global CTA exactly once", (t) => {
      const source = readSycl("pearlhash/cuda-kernel.inc");
      const starts = [ ...source.matchAll(/^[ \t]*int block_m = int\(blockIdx\.x\)(?=[;,])/gmu) ].map(({ index }) => index);
      assert.equal(starts.length, 2, "both staged and packed CUDA branches must retain swizzle");
      const fixture = plainTempDir(t, "mom-pearl-cuda-swizzle-");
      writeFiles(fixture, {
        "swizzle-full.inc": extractCppBlock(readSycl("pearlhash/cuda-common.inc"),
          "__device__ __forceinline__ bool swizzle_full_grid("),
      });
      for (const [ branch, start ] of starts.entries()) {
        const ctaEnd = source.indexOf("auto cta_coord = make_coord(block_m, block_n, _);", start);
        const warpEnd = source.indexOf("const int warp = int(threadIdx.x) >> 5;", start);
        const end = ctaEnd > start ? ctaEnd : warpEnd;
        assert.ok(end > start, `swizzle branch ${branch} is incomplete`);
        writeFiles(fixture, { "swizzle.inc": source.slice(start, end) });
        expectRun(buildNative(fixture, "pearlhash-cuda-swizzle", { binary: `swizzle-${branch}` }), [],
          { stdout: /CUDA swizzle coordinate checks passed/u });
      }
    });

    cppTest("PearlHash CUDA vector128 producers are CUTE-bijective past 4 GiB", (t) => {
      const offsets = readSycl("pearlhash/layout-offsets.h");
      const fixture = plainTempDir(t, "mom-pearl-cuda-offset-");
      // Run the kernel's even-packet calculation and guard, replacing only the load with a flag.
      const prefetch = extractBetween(readSycl("pearlhash/cuda-kernel.inc"),
        "const uint64_t even_bytes =", "auto ga =", { uniqueStart: true });
      writeFiles(fixture, { "prefetch.inc": prefetch + "prefetch = true;\n}\n" });
      const executable = buildNative(fixture, "pearlhash-cuda-offset");
      const result = expectRun(executable, [], { timeout: 10000 });
      assertMatches(result.stdout, [
        /SCATTER_GATHER is_a=1 values=2097152 PASS/u, /SCATTER_GATHER is_a=0 values=2097152 PASS/u,
        /BOUNDARIES is_a=1 .*2G=0x80000000 4G=0x100000000 PASS/u, /BOUNDARIES is_a=0 .*2G=0x80000000 4G=0x100000000 PASS/u,
        /CAST32_NEGATIVE_CONTROL rejected=PASS/u, /ROLLING_PREFETCH_SEQUENCE packets=256 B_end=0xffffffff PASS/u,
        /PRODUCER_OFFSET_TEST PASS/u,
      ]);

      // Negative control: a 32-bit truncation of the actual offset expression must be caught.
      const helper = extractCppBlock(offsets, "inline size_t nvidia_vector128_offset(");
      assert.equal(helper.match(/\breturn\b/gu)?.length, 1, "offset helper must have one return");
      writeFiles(fixture, { "offset.inc": mutate(helper, /\breturn ([^;]+);/u, "return static_cast<uint32_t>($1);") });
      buildNative(fixture, "pearlhash-cuda-offset", { flags: [ ...cpp17.O2, "-DMOM_TEST_OFFSET_OVERRIDE" ]});
      expectFailure(executable, "32-bit offset mutation unexpectedly passed",
        { timeout: 10000, stderr: /exact 4 GiB producer offset changed/u });
    });

    cppTest("PearlHash CUDA rank-128 store preserves the dense output ABI", (t) => {
      const store = extractBetween(readSycl("pearlhash/cuda-kernel.inc"), "const uint64_t dense_proof_index =", "\n}\n");
      const fixture = plainTempDir(t, "mom-pearl-cuda-store-");
      writeFiles(fixture, { "store.inc": store });
      const executable = buildNative(fixture, "pearlhash-cuda-store");
      expectRun(executable, [], { timeout: 5000,
        stdout: /CUDA_STORE_FIXTURE PASS source=actual rank128 words=256 canaries=PASS warp_coords=PASS endpoint_B=0xffffffff/u });
      expectRun(executable, [ "--duplicate" ], { timeout: 5000, stdout: /CUDA_STORE_NEGATIVE duplicate_write=REJECTED/u });
      // Mutate only the actual dense row coordinate.
      assert.equal(store.split("lane >> 3").length, 2, "dense row coordinate must have one source anchor");
      writeFiles(fixture, { "store.inc": store.replace("lane >> 3", "lane >> 2") });
      const wrong = buildNative(fixture, "pearlhash-cuda-store", { binary: "store-wrong-lane" });
      expectFailure(wrong, "wrong dense lane mutation unexpectedly passed", { timeout: 5000, stderr: /CUDA_STORE_FIXTURE FAIL/u });
    });

    cppTest("PearlHash CUDA pair proofs preserve physical coordinates", (t) => {
      const kernel = readSycl("pearlhash/cuda-kernel.inc");
      const inverseSource = extractBetween(kernel, "const uint32_t warp_tiles_n =", "\n#else");
      const storeSource = extractBetween(kernel, "const uint64_t dense_proof_index =", ";\n", { inclusiveEnd: true });
      // The rank-128 checkpoint recurrence follows its transcript-word selection; it is either the
      // even/odd split chain or the single-chain control, and both must reproduce the oracle.
      const checkpointAnchor = kernel.indexOf("const int transcript_word = (rank_chunk - 1) & 15;");
      assert.ok(checkpointAnchor > 0, "rank-128 checkpoint anchor is required");
      const split = kernel.indexOf("uint32_t lane_part_even = 0", checkpointAnchor) >= 0;
      const checkpointKind = split ? "xor2-even-odd" : "single-chain-control";
      const checkpointBody = extractBetween(kernel.slice(checkpointAnchor),
        split ? "uint32_t lane_part_even = 0" : "uint32_t lane_part = 0;",
        split ? "const uint32_t lane_part = lane_part_even ^ lane_part_odd;" : "// Every lane participates",
        { inclusiveEnd: true });
      const fixture = plainTempDir(t, "mom-pearl-cuda-pair-");
      for (const fixed of [ false, true ]) {
        // The failed private prototype decoded this warp-major index as
        // row-major 16x16 tiles. Keep that real defect as the negative control.
        const inverse = fixed ? inverseSource : [
          "const uint32_t tile_row = tile / (n / 16u), tile_col = tile % (n / 16u);",
          "const uint32_t row = row_offset + (tile_row / 4u) * 64u + (tile_row % 4u) * 2u;",
          "const uint32_t col = (tile_col / 4u) * 64u + (tile_col % 4u) * 2u;",
        ].join("\n");
        writeFiles(fixture, {
          "pair_dense_mapping_generated.h": `#include <array>
#include <cstdint>
#include <cstdlib>
#ifndef CUTE_UNROLL
#define CUTE_UNROLL
#endif
namespace pair_mapping_actual {
using std::uint8_t;
using std::uint32_t;
using std::uint64_t;
struct Point { uint64_t row, col; };
inline Point actual_hash_inverse(uint64_t tile, uint32_t n, uint32_t row_offset) {
${inverse}
return {row,col}; }
inline uint64_t actual_dense_store_index(uint32_t block_m, uint32_t warp_m,
uint32_t block_n, uint32_t warp_n, uint32_t n, uint32_t lane) {
${storeSource}
return dense_proof_index; }
inline uint32_t pearlhash_xor3(uint32_t a, uint32_t b, uint32_t c) { return a ^ b ^ c; }
struct CheckpointAccumulator {
const std::array<uint32_t, 128>* values;
std::array<uint8_t, 128>* touched;
uint32_t operator()(int index) const {
if (index < 0 || index >= 128) std::abort();
++(*touched)[static_cast<unsigned>(index)];
return (*values)[static_cast<unsigned>(index)];
} };
inline uint32_t actual_checkpoint(const std::array<uint32_t, 128>& values,
std::array<uint8_t, 128>& touched) {
CheckpointAccumulator accumulator{&values, &touched};
${checkpointBody}
return lane_part; }
// extracted_source_kind=${checkpointKind}
}`,
        });
        const executable = buildNative(fixture, "pearlhash-cuda-pair");
        checkControl(executable, [], !fixed, /PASS pair_dense_mapping/u,
          /hash inverse disagrees with dense producer coordinate/u, 5000);
      }
    });

    function checkSelector(source, exercise, mutations) {
      exercise(source);
      for (const [ from, to ] of mutations) {
        assert.ok(typeof from === "string" && typeof to === "string");
        const mutant = mutate(source, from, to);
        assert.throws(() => exercise(mutant), `Mutation escaped: ${from}`);
      }
    }

    test("PearlHash compact fixed-K dispatch preserves its ABI and generic fallback", () => {
      const source = readSycl("pearlhash/cuda-compact-kernel.inc");
      const wrapper = extractCppBlock(source, 'extern "C" __global__ __launch_bounds__(256)');
      const helper = extractCppBlock(source, "__device__ __forceinline__ void compact_gemm_impl(");
      // The public kernel parameters are the launch ABI; the dispatch must forward all of them.
      const parameters = wrapper.match(/void compact_gemm\(([^)]*)\)/u)?.[1];
      assert.ok(parameters);
      const names = parameters.split(",").map(part => part.trim().match(/\w+$/u)?.[0] ?? "");
      const kIndex = names.indexOf("k");
      assert.ok(kIndex >= 0);
      const start = wrapper.search(/\bif\s*\(\s*k\s*==/u);
      assert.ok(start >= 0);
      const dispatch = wrapper.slice(start, wrapper.lastIndexOf("}"));
      const binding = helper.match(/const int k = ([^;\n]+);/u)?.[1];
      assert.ok(binding);
      // Execute the actual scalar dispatch/argument list, not a second hand-written selector.
      // This CPU-only fixture deliberately does not emulate the CUDA numerical body.
      const exercise = (body) => {
        const calls = [ ...body.matchAll(/compact_gemm_impl<(\d+)>\(([^;]+)\);/gu) ];
        assert.equal(calls.length, 2);
        const js = body.replace(/compact_gemm_impl<(\d+)>\(([^;]+)\);/gu, "return {fixed:$1,args:[$2]};");
        const invoke = runInNewContext(`((${names.join(",")}) => { const storage={fixture:true}; ${js} })`);
        const effective = runInNewContext(`((FixedK,input_k) => (${binding}))`);
        for (const k of [ -2147483648, -1, 0, 1, 127, 128, 256, 2048, 4096, 8192,
          65535, 65536, 65537, 2147483520, 2147483647 ]) {
          const args = names.map((_, index) => index === kIndex ? k : index + 100);
          const result = invoke(...args);
          assert.equal(result.fixed, k === 65536 ? 65536 : 0);
          assert.equal(result.args[0].fixture, true);
          assert.deepEqual(Array.from(result.args).slice(1), args);
          assert.equal(effective(result.fixed, k), k);
        }
      };
      checkSelector(dispatch, exercise, [
        [ "k == 65536", "k == 8192" ], [ "compact_gemm_impl<0>", "compact_gemm_impl<65536>" ],
      ]);
    });

    test("PearlHash initial selector scores and records each winning rank exactly", () => {
      const source = readSycl("pearlhash/cuda-compact-kernel.inc");
      const exercise = (code) => {
        const prepare = extractCppBlock(code, "void selector_prepare(");
        // Preserve C++ integer division while exercising its actual score/update in JS.
        const scoreText = prepare.match(/score\+=([^;]+);/u)?.[1]?.replaceAll("lane/4", "(lane>>2)");
        assert.ok(scoreText);
        const score = runInNewContext(`((word,groups,counts,lane) => {
          let score=0; for(let s=0;s<4;++s) {
            const rank=(word>>>(8*s))&127; score+=${scoreText};
          } return score;
        })`);
        const updateText = extractCppBlock(prepare, "      if(lane<4) {").replace("if(lane<4)", "")
          .replace(/const unsigned /gu, "const ")
          .replaceAll("winner/4", "(winner>>2)");
        const update = runInNewContext(`((word,groups,counts,winner,lane) => ${updateText})`);
        for (let rank = 0; rank < 120; ++rank) {
          for (let winner = 0; winner < 16; ++winner) {
            const groups = Array.from({ length: 16 }, () =>
              Array.from({ length: 4 }, () => ({ ranks: new Uint8Array(128) })));
            const counts = Array.from({ length: 16 }, () => Array.from({ length: 4 }, () => new Uint8Array(8)));
            const word = rank * 0x01010101;
            assert.equal(score(word, groups, counts, winner), 18);
            for (let repeat = 0; repeat < 3; ++repeat) {
              for (let lane = 0; lane < 4; ++lane) { update(word, groups, counts, winner, lane); }
              assert.equal(score(word, groups, counts, winner), 0);
              for (let lane = 0; lane < 4; ++lane) { assert.equal(counts[winner]?.[lane]?.[rank & 7], 1); }
            }
            assert.equal(score((rank + 8) * 0x01010101, groups, counts, winner), 54);
          }
        }
      };
      checkSelector(source, exercise, [
        [ "ranks[rank]?0:", "ranks[rank]?1:" ],
        [ "if(!groups[winner][lane].ranks[rank])", "if(true)" ],
      ]);
    });

    test("PearlHash selector swaps and score keys remain exact and bounded", () => {
      const source = readSycl("pearlhash/cuda-compact-kernel.inc");
      const exercise = (code) => {
        const body = (signature) => {
          const block = extractCppBlock(code, signature);
          return block.slice(block.indexOf("{") + 1, block.lastIndexOf("}")).replace(/#pragma unroll/gu, "")
            .replace(/for\(unsigned /gu, "for(let ")
            .replace(/\bconst unsigned\b/gu, "const")
            .replace(/\bunsigned\s+(?=[a-z])/gu, "let ")
            .replace(/\bunsigned\(/gu, "Number(");
        };
        // These execute the actual scalar helpers, not the warp intrinsics. Every source group contains eight ranks, so
        // removing an absent rank is deliberately outside this contract.
        const context = { max: Math.max, Number };
        const refresh = runInNewContext(`((g) => {${body("__device__ __forceinline__ void refresh(")}})`, context);
        const swap = runInNewContext(`((g,outgoing,incoming) => {${body("__device__ __forceinline__ unsigned swap_max(")}})`, context);
        const exchange = runInNewContext(`((g,outgoing,incoming) => {${body("__device__ __forceinline__ void exchange(")}})`,
          { ...context, refresh });
        const group = (values) => {
          const ranks = new Uint8Array(128), banks = new Uint8Array(8);
          for (const rank of values) { ranks[rank] = (ranks[rank] ?? 0) + 1; }
          for (let rank = 0; rank < 128; ++rank) {
            if (ranks[rank]) { banks[rank & 7] = (banks[rank & 7] ?? 0) + 1; }
          }
          const maximum = Math.max(...banks);
          return { ranks, banks, maximum, at_maximum: Array.from(banks).filter(value => value === maximum).length };
        };
        const fixtures = [ Array(8).fill(0), Array.from({ length: 8 }, (_, i) => i),
          Array.from({ length: 8 }, (_, i) => 8 * i), [ 0, 0, 8, 8, 16, 1, 1, 9 ]];
        for (let seed = 0; seed < 12; ++seed) {
          fixtures.push(Array.from({ length: 8 }, (_, i) =>
            (Math.imul(seed + 17, i * 41 + 13) ^ (i << (seed & 3))) & 127));
        }
        for (const values of fixtures) {
          for (let out = 0; out < values.length; ++out) {
            for (let incoming = 0; incoming < 128; ++incoming) {
              const original = group(values), next = values.slice();
              next[out] = incoming;
              const expected = group(next);
              assert.equal(swap(original, values[out], incoming), expected.maximum);
              exchange(original, values[out], incoming);
              assert.deepEqual(original, expected);
            }
          }
        }
        const swaps = extractCppBlock(code, "__device__ __forceinline__ uint32_t swap_checkpoint(");
        const prepare = extractCppBlock(code, "void selector_prepare(");
        const weightTexts = [ ...code.matchAll(/\(((?:s|stream)<2\?\d+:\d+)\)/gu) ].map(match => match[1]);
        assert.equal(weightTexts.length, 2);
        const weights = weightTexts.map(expression => runInNewContext(`((s,stream=s) => (${expression}))`));
        const terms = Array.from({ length: 4 }, (_, s) => Number(weights[0](s)));
        assert.deepEqual(terms, Array.from({ length: 4 }, (_, s) => Number(weights[1](s))));
        assert.ok(terms.every(value => Number.isSafeInteger(value) && value > 0));
        // One replacement changes each group's maximum by at most one.
        const bound = 2 * terms.reduce((sum, value) => sum + value, 0);
        assert.ok(bound < 256);
        const keyText = swaps.match(/const unsigned local=__reduce_min_sync\(0xffffffffu,([^;\n]+)\);/u)?.[1];
        const acceptText = swaps.match(/if\((\(key>>\d+\)<\d+)\) \{/u)?.[1];
        assert.ok(keyText && acceptText);
        const key = runInNewContext(`((delta,thread) => (${keyText.replace(/unsigned\(/gu, "Number(")}))`, { Number });
        const accept = runInNewContext(`((key) => (${acceptText}))`);
        for (let delta = -bound; delta <= bound; ++delta) {
          for (let lane = 0; lane < 128; ++lane) {
            const actual = Number(key(delta, lane));
            assert.ok(Number.isSafeInteger(actual) && actual >= 0 && actual <= 0xffffffff);
            assert.equal(Boolean(accept(actual)), delta < 0);
            if (lane) { assert.ok(actual > key(delta, lane - 1)); }
          }
        }
        const greedyText = prepare.match(/key=(\([^;\n]*score[^;\n]+);/u)?.[1];
        assert.ok(greedyText);
        const greedy = runInNewContext(`((score,sizes,lane) => (${greedyText}))`);
        const dimensions = prepare.match(/if\(lane<(\d+)&&sizes\[lane\]<(\d+)\)/u);
        assert.ok(dimensions);
        const bins = Number(dimensions[1]), capacity = Number(dimensions[2]);
        assert.equal(bins * capacity, 128);
        const maxScore = (2 * capacity + 1) * terms.reduce((sum, value) => sum + value, 0);
        for (const score of [ 0, 1, maxScore ]) {
          for (let size = 0; size < capacity; ++size) {
            for (let lane = 0; lane < bins; ++lane) {
              const actual = Number(greedy(score, Array(bins).fill(size), lane));
              assert.ok(Number.isSafeInteger(actual) && actual >= 0 && actual <= 0xffffffff);
              assert.ok(actual < greedy(score + 1, Array(bins).fill(0), 0));
              if (lane) { assert.ok(actual > greedy(score, Array(bins).fill(size), lane - 1)); }
              if (size) { assert.ok(actual > greedy(score, Array(bins).fill(size - 1), bins - 1)); }
            }
          }
        }
      };
      checkSelector(source, exercise, [
        [ "g.at_maximum==1", "g.at_maximum==0" ],
        [ "b=incoming&7", "b=incoming&3" ],
        [ "unsigned(delta+256)*128+thread", "unsigned(delta+256)*64+thread" ],
      ]);
    });

    require("./logic/pearlhash-compact");

    cppTest("PearlHash compact admission commits geometry only after native admission", async (t) => {
      const host = readSycl("pearlhash/pearlhash.cpp"), compactPolicy = readSycl("pearlhash/compact-policy.inc");
      const admission = extractBetween(host, "bool native_int8_route = false", "if (st.have_header &&");
      const shape = extractCppBlock(compactPolicy, "  static bool supports(int m, int n, int requested_k, int requested_rank) {");
      const { fixture, source, executable } = cppFixture(t, "mom-compact-admission-", "pearlhash-compact-admission.cpp", "probe", "test.cpp");
      const compile = () => compileCpp(executable, [ ...cpp17.O2, "-DMOM_SYCL_HAS_CUDA=1", "-DMOM_SYCL_HAS_HIP=1",
        "-I" + fixture, "-I" + path.join(syclRoot, "pearlhash"), "-I" + path.join(repoRoot, "native"), source ]);
      await checkFragments(t, fixture, { "admission.inc": admission, "shape.inc": shape },
        compile, /COMPACT_ADMISSION_PASS cases=32/u, [
          [ "source-derived admission, stale-state reset and target scaling" ],
          [ "old private-flag requirement really fails", /private flag still required/u, "shape.inc",
            "return m > 0", 'return std::getenv("MOM_PRIVATE_COMPACT") && m > 0' ],
          [ "pre-admission geometry really fails", /wrong compact admission/u, "admission.inc",
            "cuda_native_int8_route && st.cuda.compact", "CompactProfile::supports(m,n,k,rank)" ],
        ]);
    });

    cppTest("PearlHash shared matrices survive optional allocation faults", (t) => {
      const state = readSycl("pearlhash/state.inc"), hip = readSycl("pearlhash/hip-jit.inc");
      const fixture = plainTempDir(t, "mom-pearl-allocation-");
      writeFiles(fixture, {
        "pearlhash_allocation_policy.inc": extractCppBlock(state, "static bool pearlhash_required_layout_admitted("),
        "pearlhash_native_allocation.inc": extractCppBlock(readSycl("lib-internal.h"), "inline void mom_clear_async_errors(") +
          extractBlocks(state, [ "template <typename T> static T* alloc_buffer(",
            "template <typename T> static T* alloc_optional(", "static void free_allocations(" ], "\n"),
        "hip-layout-admission.inc": extractBetween(hip, "if (!b.Ap || !b.Bp)", "if (!mom_is_hip(") + "    return true;\n",
      });
      expectRun(buildNative(fixture, "pearlhash-allocation", { include: [ syclRoot ]}), [],
        { stdout: /allocation admission and native fallback passed/u });
    });

    cppTest("PearlHash HIP buffer loads preserve bounded packed input and gfx12 descriptor flags", (t) => {
      const source = readSycl("pearlhash/hip-kernel.inc");
      const helper = extractCppBlock(source, "DEV __amdgpu_buffer_rsrc_t pearlhash_input_resource(");
      const loads = source.match(/[ab]\[[ij]\] = __builtin_amdgcn_raw_buffer_load_b64\([\s\S]*?\);/gu);
      assert.equal(loads?.length, 2);
      const [ loadA, loadB ] = loads || [];
      assert.ok(loadA && loadB);
      const fixture = plainTempDir(t, "mom-pearl-hip-buffer-");
      writeFiles(fixture, { "load-a.inc": loadA, "load-b.inc": loadB });
      const zeroFlags = mutate(helper, "0x31004000u", "0u");
      const divergentCount = mutate(helper, "const int count = __builtin_amdgcn_readfirstlane(", "const int count = (");
      for (const k of [ 2048, 8192, 65536 ]) {
        for (const [ variant, expected ] of [
          [ helper, /PASS actual-source HIP resource/u ],
          [ zeroFlags, /invalid gfx12 resource/u ],
          [ divergentCount, /must both be explicitly wave-uniform/u ],
        ]) {
          writeFiles(fixture, { "input-resource.inc": variant });
          const executable = buildNative(fixture, "pearlhash-hip-buffer", { flags: [ ...cpp17.O2, `-DPEARLHASH_K=${k}` ]});
          expectRun(executable, [], { status: variant === helper ? 0 : 1, combined: expected });
        }
      }
    });

    function checkHipProof(t, kernel, files, mutations, { flags, oracle, openings, stderr, shapes }) {
      const fixture = plainTempDir(t, `mom-pearl-hip-${kernel}-`);
      fs.copyFileSync(path.join(syclRoot, "pearlhash/proof-axis.h"), path.join(fixture, "proof-axis.h"));
      for (const [ variant, file, from, to ] of [[ "valid" ], ...mutations ]) {
        writeFiles(fixture, file ? { ...files, [file]: mutate(files[file], from, to) } : files);
        for (const [ k, rank, pass = variant === "valid" ] of shapes(variant)) {
          const executable = buildNative(fixture, "pearlhash-hip-" + kernel, {
            binary: `hip-${kernel}-${variant}-${k}-${rank}`,
            flags: [ ...flags, `-DPEARLHASH_K=${k}`, `-DPEARLHASH_RANK=${rank}` ],
          });
          const summary = `CPU ${oracle} oracle passed: K=${k} rank=${rank} checkpoints=${k / rank} openings=${openings}`;
          checkControl(executable, [], !pass, new RegExp(summary, "u"), stderr);
        }
      }
    }

    cppTest("PearlHash HIP lane transcripts match their canonical openings, tails and coordinates", (t) => {
      const source = readSycl("pearlhash/hip-kernel.inc");
      // Slice the fused kernel's fold, lane LDS row, coordinates and tail guard into a CPU oracle
      // that recomputes each opening from the host axes; the mutations prove each slice matters.
      const files = {
        "checkpoint-fold.inc": extractCppBlock(source, "    if ((kk + 32) % PEARLHASH_RANK == 0) {") + "\n",
        "lane-row.inc": extractBetween(source, "  uint32_t* const transcript =", "\n") + "\n",
        "coordinates.inc": extractBetween(source, "  const uint32_t proof_quarter =", ";\n", { inclusiveEnd: true }) +
          extractBetween(source, "  const uint32_t proof_row =", "  if (active_wave &&"),
        "tail-guard.inc": extractBetween(source, "active_wave &&", ") {\n    uint32_t tr_hash[16];") + "\n",
      };
      checkHipProof(t, "transcript", files, [
        [ "reduction", "checkpoint-fold.inc", "(uint32_t)acc[i][3][2] ^ ", "" ],
        [ "slot", "checkpoint-fold.inc", "checkpoint & 15", "checkpoint & 7" ],
        [ "wrap", "checkpoint-fold.inc", "checkpoint < 16", "checkpoint < 8" ],
        [ "lane-row", "lane-row.inc", "threadIdx.x * 17u", "threadIdx.x * 8u" ],
        [ "coordinate", "coordinates.inc", "proof_quarter * 4u", "proof_quarter * 8u" ],
        [ "quarter", "coordinates.inc", "* 2u + (uint32_t)(lane >> 5)", "+ (uint32_t)(lane >> 5) * 2u" ],
        [ "tail", "tail-guard.inc", "tile_row + PEARLHASH_ER <= m / 16", "tile_row < m / 16" ],
      ], {
        flags: [ "-std=c++17", "-O2", ...cppWarnings, "-Wno-unknown-pragmas", "-pedantic" ],
        oracle: "lane transcript", openings: 128,
        stderr: /lane transcript differs|tail group published|not canonical|cover complete groups/u,
        shapes: () => [[ 2048, 128 ], [ 4096, 128 ], [ 4096, 256 ], [ 8192, 128 ]],
      });
    });

    cppTest("PearlHash HIP scalar-operand kernel matches its canonical openings and keeps scalar loads wave-uniform", (t) => {
      const source = readSycl("pearlhash/hip-kernel.inc"), matrix = readSycl("pearlhash/matrix.inc");
      const common = readSycl("pearlhash/cuda-common.inc");
      // Run the whole wave32 packed-dot kernel on the host: the shared helpers up to the first kernel, then the second
      // kernel itself. The mutations prove the oracle sees each part of the work split.
      const kernel = extractBetween(source, 'extern "C" __global__ __launch_bounds__(PEARLHASH_ER * 32)', "\n#endif\n#endif") + "\n";
      // The JIT kernels write the host Result layout, so all three must keep the same number of winner slots.
      const slots = [ source, matrix, common ].map((text) => text.match(/kPearl[hH]ashWinners = (\d+);/u)?.[1]);
      assert.ok(slots[0] && slots.every((value) => value === slots[0]), `PearlHash winner slots differ: ${slots}`);
      const files = {
        "kernel-scalar.inc": kernel,
        "kernel-prelude.inc": extractBetween(source, "#ifndef PEARLHASH_ER", "#if defined(__gfx1100__)"),
      };
      const mutations = {
        rotation: [ "13 * ((PEARLHASH_K", "11 * ((PEARLHASH_K" ],
        slot: [ "(checkpoint & 15)", "(checkpoint & 7)" ],
        quarter: [ "quarter * 256 +", "quarter * 128 +" ],
        piece: [ "&b_stage[b_word + j * 128 + g * 32]", "&b_stage[b_word + j * 128 + g * 16]" ],
        coordinate: [ "proof_quarter * 4u", "proof_quarter * 8u" ],
        line: [ "quarter_pair * 64u", "quarter_pair * 32u" ],
        tail: [ "tile_row + PEARLHASH_ER > m / 16", "tile_row > m / 16" ],
        lone: [ "(slot && !paired)", "(slot > 1u)" ],
        uniform: [ "(int)(threadIdx.x / 32)", "(int)(threadIdx.x / 16)" ],
      };
      // K/rank 16 (one visit per slot), 24 (slots 0-7 fold twice), 32 and 64 (rolled folds) for the kernel as it is;
      // each mutation at K/rank 24, and the rotation count also at 16, where no slot is rolled and it cannot matter.
      const edits = Object.entries(mutations).map(([ variant, edit ]) => [ variant, "kernel-scalar.inc", ...edit ]);
      checkHipProof(t, "scalar", files, edits, {
        flags: [ "-std=c++17", "-O2", "-pthread", ...cppWarnings, "-Wno-unknown-pragmas", "-fno-strict-aliasing" ],
        oracle: "scalar-operand kernel", openings: 384,
        stderr: /checksum differs|winner count differs|differs between lanes|not a winning canonical opening/u,
        shapes(variant) {
          if (variant === "valid") { return [[ 512, 32 ], [ 768, 32 ], [ 1024, 32 ], [ 2048, 32 ]]; }
          return variant === "rotation" ? [[ 512, 32, true ], [ 768, 32 ]] : [[ 768, 32 ]];
        },
      });
    });

    cppTest("PearlHash HIP reuses bounded row slices without changing global proof coordinates", (t) => {
      const source = readSycl("pearlhash/hip-jit.inc"), kernel = readSycl("pearlhash/hip-kernel.inc");
      const state = readSycl("pearlhash/state.inc");
      const fixture = plainTempDir(t, "mom-pearl-hip-slices-");
      writeEnvFlagParser(fixture);
      writeFiles(fixture, {
        "hip-launch.inc": extractCppBlock(source, "  void launch("),
        "hip-wait.inc": extractCppBlock(source, "  void wait(double learned_us)"),
        "hip-wave-groups.inc": extractCppBlock(kernel, "DEV void wave_groups("),
        "transcript-allocation.inc": extractBetween(state, "constexpr uint64_t transcript_limit =",
          "if (transcript_bytes > 0 &&"),
      });
      const executable = path.join(fixture, "slices");
      const er = 13; // kAmdLaneRows: thirteen 16-row tiles per wave
      // One launch unit per 13x4-tile group (gfx12 WMMA), two (the split kernels), and the scalar-operand dot4 shape
      // (one 13-wave block per quarter pair and pair of column groups).
      const launches = [ 1024, 2048, 3072, 4096, 5632, 8192, 16384 ]
        .flatMap(k => [[ k, 1, 0 ], [ k, 2, 0 ], [ k, 2, 1 ]]);
      for (const [ k, units, scalar ] of launches) {
        const result = runCpp(executable, [ "-std=c++17", "-O2", ...cppWarnings,
          "-Wno-unused-parameter", "-Wno-range-loop-construct", "-pedantic", "-I" + fixture,
          `-DPEARLHASH_ER=${er}`, "-DPEARLHASH_K=" + k, "-DPEARLHASH_UNITS=" + units, "-DPEARLHASH_SCALAR=" + scalar,
          native("pearlhash-hip-slices.cpp") ]);
        const cacheRows = Math.max(16, Math.min(64, Math.floor(131072 / k)));
        const chunkRows = cacheRows * er * 16;
        assert.match(result.stdout,
          new RegExp(`CPU fused launch oracle passed: K=${k} cache_rows=${cacheRows} chunk_rows=${chunkRows}`));
      }
    });

    pearlProbe("PearlHash portable OpenCL launches bound work without changing other backends",
      "launch-budget", "sycl-search.inc", "static size_t pearlhash_portable_launch_groups(",
      /bounded with complete tile coverage/);

    cppTest("PearlHash split queues retire independently before retry", (t) => {
      const production = readSycl("pearlhash/pearlhash.cpp");
      const attempt = production.indexOf("attempt_start =");
      const start = production.indexOf("\n  } catch (...)", attempt);
      assert.ok(attempt >= 0 && start > attempt);
      // Retire only the catch block, independent of whichever success-path code follows it.
      const block = "  } " + extractCppBlock(production.slice(production.indexOf("catch (...)", start)), "catch (...)");
      const prep = 'sycl_cleanup_noexcept("pearlhash preparation", [&] { st.prep_queue.wait_and_throw(); });';
      assert.ok(block.includes(prep));
      const { fixture, source, executable } = cppFixture(
        t, "mom-pearl-split-cleanup-", "pearlhash-split-cleanup.cpp", "probe", "fixture.cpp");
      for (const fixed of [ false, true ]) {
        writeFiles(fixture, { "catch.inc": fixed ? block : block.replace(prep, "") });
        compileCpp(executable, [ ...cpp17.O2, source ]);
        for (const [ targetFault, prepFault ] of [[ 0, 0 ], [ 1, 0 ], [ 0, 1 ], [ 1, 1 ]]) {
          checkControl(executable, [ targetFault, prepFault ], !fixed,
            "PASS PearlHash split preparation cleanup\n", /both queue cleanups/, FIXTURE_RUN_TIMEOUT);
        }
      }
    });

    cppTest("PearlHash submitted legacy native faults propagate without fallback", async (t) => {
      const host = readSycl("pearlhash/pearlhash.cpp"), dispatch = readSycl("pearlhash/dispatch.inc");
      const state = readSycl("pearlhash/state.inc");
      // These spans intersect. Check each anchor against its own predecessor, preserving first-match searches.
      const after = (anchor, from = 0) => {
        const index = host.indexOf(anchor, from);
        assert.ok(index > from, "Missing or misplaced PearlHash anchor: " + JSON.stringify(anchor));
        return index;
      };
      // Invalidate the previous share before validation. The validation body is not self-contained in this probe.
      const invalidateStart = after("  g_pf.count = 0;"), invalidateEnd = after("  if (!input ||", invalidateStart);
      const waitStart = after("  if (search_backend == PearlHashSearchBackend::hip_jit ||");
      const uploadEnd = after("  if (is_test && q.get_device().is_gpu())", waitStart);
      const drain = host.indexOf("\n  } catch (...)", waitStart), waitEnd = drain < 0 ? uploadEnd : drain;
      const uploadStart = Math.min(after("  if (!st.have_header ||"), after("  uint8_t tgtLE[32];"));
      assert.ok(waitStart > invalidateEnd && uploadStart > invalidateEnd);
      assert.ok(waitEnd > waitStart && uploadEnd >= waitEnd);
      const pairCatch = extractCppBlock(host.slice(after("catch (...)", waitEnd)), "catch (...)");
      assert.ok(pairCatch.length > 0);
      const readbackEnd = after("  // search() retains", uploadEnd);
      const commitStart = after("  if (!b.result->found)", waitEnd), commitEnd = after("\n}", commitStart);
      const readbackStart = after("  const auto run_readback =", waitEnd);
      const commitFixedStart = after("  const auto commit_fixed_b = [&] {", waitEnd);
      assert.ok(commitFixedStart > readbackStart);
      const commitFixedEnd = after("\n  if (is_test &&", commitFixedStart);
      const stateStart = after("  const bool prior_fixed_b_valid = st.fixed_b_valid;");
      const stateEnd = after("\n\n", stateStart);
      const pairModeStart = after("  [[maybe_unused]] const bool tuned_sycl =", stateEnd);
      const axesStart = after("  b.proof_rows = compact_mode", pairModeStart);
      const axesEnd = after("  if (st.have_header && st.header_pair_dist8 != paired_axes)", axesStart);
      const pairModeEnd = after("  bool reuse_fixed_b = false;", pairModeStart);
      const pairReuseDeclEnd = host.indexOf("\n", pairModeEnd) + 1;
      const pairHeaderStart = after("    if (!st.have_header ||", pairModeEnd);
      const pairReuseStart = after("    reuse_fixed_b = fixed_b_route", pairHeaderStart);
      const pairReuseEnd = after(";\n", pairReuseStart) + 2;
      const fixedSeedStart = after(
        "    // The producer needs the selected B seed before it submits roots/noise/packing.", pairReuseEnd);
      const fixedSeedAssignment = "    b.fixed_b_seed = reuse_fixed_b ? prior_fixed_b_seed : attempt_seed;";
      const fixedSeedEnd = after(fixedSeedAssignment, fixedSeedStart) + fixedSeedAssignment.length;
      const { fixture, source, executable } = cppFixture(t, "mom-pearl-native-fault-", "pearlhash-fault.cpp",
        "pearlhash_fault");
      const mutantExecutable = path.join(fixture, "pearlhash_fault_mutant");
      writeEnvFlagParser(fixture);
      for (const file of [ "claim.h", "proof-axis.h" ]) {
        fs.copyFileSync(path.join(syclRoot, "pearlhash", file), path.join(fixture, file));
      }
      const tensor = readSycl("pearlhash/tensor-search.inc");
      const tensorGeometry = tensor.match(/^constexpr int kPearlTensorBlock = .+;$/mu);
      assert.ok(tensorGeometry);
      fs.writeFileSync(path.join(fixture, "tensor-supports.inc"), `${tensorGeometry[0]}\n` +
        extractCppBlock(tensor, "static bool pearlhash_tensor_search_supports("));
      // This fixture exercises the legacy pair and HIP/CUDA lifecycle, not compact root caching.
      // Exclude the compact and retained proof paths; retain actual legacy operations,
      // target conversion, exception boundaries, and the compiled stale-header negative.
      const compactRoots = extractCppBlock(host, "    if (compact_mode && reuse_fixed_b) {");
      const eagerStart = after("  if (compact_mode) {", commitStart);
      const lazyStart = after("if (q.get_device().is_gpu()) {", eagerStart);
      assert.ok(lazyStart < commitEnd);
      const legacyCommit = host.slice(commitStart, eagerStart) + "  " + host.slice(lazyStart, commitEnd);
      assert.doesNotMatch(legacyCommit, /compact_mode|compact_roots|retain_levels/u);
      const compactKey = /if \(compact_mode\)\s+CompactProfile::derive_key\(input,\s*st\.key\);\s+else\s+/u;
      assert.equal(host.split(compactKey).length, 2);
      const legacyUpload = host.slice(uploadStart, uploadEnd).replace("    sycl::event compact_roots_ready;\n", "")
        .replace(compactRoots, "")
        .replace(compactKey, "")
        .replace("compact_mode && reuse_fixed_b ? &compact_roots_ready : nullptr", "nullptr");
      assert.doesNotMatch(legacyUpload, /compact_mode|CompactProfile|compact_roots_ready/u);
      const legacyCommitFixed = host.slice(commitFixedStart, commitFixedEnd);
      assert.doesNotMatch(legacyCommitFixed, /compact_mode|compact_roots/u);
      const compactDispatch = extractCppBlock(dispatch, "    if (cuda->compact) {").trimEnd() + " else ";
      assert.equal(dispatch.split(compactDispatch).length, 2);
      const pairHeader = host.slice(pairHeaderStart, pairReuseEnd).replace(compactKey, "");
      writeFiles(fixture, {
        "dispatch.inc": dispatch.replace(compactDispatch, "    "),
        "invalidate.inc": host.slice(invalidateStart, invalidateEnd),
        "state-invalidation.inc": host.slice(stateStart, stateEnd),
        "state-ensure.inc": extractCppBlock(state, "  void ensure(int m_"),
        "state-release.inc": extractCppBlock(state, "  void release() noexcept"),
        "wait.inc": host.slice(waitStart, waitEnd),
        "upload.inc": legacyUpload,
        "readback.inc": host.slice(uploadEnd, readbackEnd),
        "run-readback.inc": host.slice(readbackStart, commitFixedStart),
        "commit-fixed-b.inc": legacyCommitFixed,
        "commit.inc": legacyCommit,
        "pair-mode.inc": host.slice(pairModeStart, axesStart) + host.slice(axesEnd, pairReuseDeclEnd),
        "pair-header.inc": pairHeader,
        "fixed-b-seed.inc": host.slice(fixedSeedStart, fixedSeedEnd),
        "pair-catch.inc": pairCatch,
      });
      const compilerArgs = [ ...cpp17.O2, "-DMOM_SYCL_HAS_CUDA=1", "-DMOM_SYCL_HAS_HIP=1",
        "-DMOM_SYCL_ADAPTIVECPP_CUDA=1", source ];
      compileCpp(executable, compilerArgs);
      const defaultEnv = { ...process.env }, disabledEnv = { ...process.env, MOM_PEARLHASH_FIXED_B: "0" };
      delete defaultEnv["MOM_PEARLHASH_FIXED_B"];
      const probe = (mode, reuse, stdout, options) => expectRun(executable, [ mode, reuse, "0", "0" ],
        { ...options, stdout });
      await t.test("CUDA pair decline after key admission cannot fall back", () =>
        probe("pair", "0", "PASS actual-source Pearl pair decline fails closed\n"));
      await t.test("CUDA pair fixed-B miss, hit, invalidation, and fault stay source-consistent", () =>
        probe("pair-lifecycle", "0", "PASS actual-source Pearl pair fixed-B lifecycle\n", { timeout: 5000 }));
      await t.test("Battlemage ESIMD fixed-B miss, hit, invalidation, test attempt, and fault stay source-consistent",
        () => probe("esimd-lifecycle", "1", "PASS actual-source Pearl ESIMD fixed-B lifecycle\n",
          { timeout: 5000, env: defaultEnv }));
      await t.test("Battlemage ESIMD comparison knob keeps the B seed and prepares B again", () =>
        probe("esimd-lifecycle", "0", "PASS actual-source Pearl ESIMD fixed-B seed kept, B prepared again\n",
          { timeout: 5000, env: disabledEnv }));
      await t.test("Pascal shared DP4A uses the same fixed-B seed with and without reuse", linuxOnly, () => {
        for (const [ reuse, env ] of [[ "1", defaultEnv ], [ "0", disabledEnv ]]) {
          probe("pascal-lifecycle", reuse, /^PASS actual-source Pearl Pascal fixed-B/u, { timeout: 5000, env });
        }
      });
      await t.test("CUDA pair header-invalidation mutation is rejected", (t) => {
        const headerInvalidation = "      st.have_header = false;\n";
        assert.equal(pairHeader.split(headerInvalidation).length, 2,
          "fixture must contain one extracted header invalidation assignment");
        t.after(() => fs.writeFileSync(path.join(fixture, "pair-header.inc"), pairHeader));
        fs.writeFileSync(path.join(fixture, "pair-header.inc"),
          pairHeader.replace(headerInvalidation, "      /* mutated: stale header state */\n"));
        compileCpp(mutantExecutable, compilerArgs);
        expectFailure(mutantExecutable, "stale-header mutant unexpectedly passed", {
          args: [ "pair-lifecycle", "0", "0", "0" ], timeout: 5000, stderr: /header change reused fixed B/u,
        });
      });
      const backends = [ "CUDA", "HIP" ];
      const attempts = probeGroups(t, executable, "PASS actual-source Pearl native fault boundary\n");
      for (const [ hip, name ] of backends.entries()) {
        const operations = hip
          ? [[ 3, "preparation" ], [ 6, "launch" ], [ 4, "A event wait" ], [ 5, "B event wait" ],
            [ 8, "A event query" ], [ 9, "B event query" ]]
          : [[ 2, "queue wait" ], [ 3, "preparation" ], [ 6, "launch" ]];
        await attempts(name + " native dispatch and completion", [
          [ name + " wait succeeds", 0, hip, 0, 0 ],
          [ name + " native attempt succeeds", 1, hip, 0, 0 ],
          [ name + " unavailable JIT retains SYCL", 1, hip, 1, 0 ],
          ...[ "std::exception", "std::string" ].flatMap((error, kind) => [
            [ `${name} wait propagates ${error}`, 0, hip, 7, kind ],
            ...operations.map(([ stage, op ]) => [ `${name} ${op} propagates ${error}`, 1, hip, stage, kind ]),
          ]),
        ]);
      }
      // Bits zero and one select the exception type and an independent cleanup failure.
      const faults = (mode, route, operations, describe) => operations.flatMap(([ stage, op ]) =>
        [ "exception", "string", "exception despite cleanup failure", "string despite cleanup failure" ]
          .map((error, code) => [ `${describe(op)} ${error}`, mode, route, stage, code ]));
      const capture = probeGroups(t, executable, "PASS actual-source Pearl native proof capture\n");
      for (const [ hip, name ] of backends.entries()) {
        await capture(name + " winning proof readbacks", [
          [ name + " retains exact winning leaves", "capture", hip, 0, 0 ],
          ...faults("capture", hip, [[ 14, "A readback" ], [ 15, "B readback" ], [ 2, "completion" ]],
            op => `${name} ${op} fails closed with`),
        ]);
      }
      const copies = probeGroups(t, executable, "PASS actual-source Pearl queued-copy lifetime\n");
      await copies("Healthy deferred copies", [
        [ "healthy deferred target upload", "copies", 0, 0, 0 ],
        [ "healthy deferred commitment readbacks", "copies", 1, 0, 0 ],
      ]);
      for (const [ heading, readback, operations ] of [
        [ "Upload and native completion faults", 0, [[ 2, "upload completion" ], [ 7, "native completion" ]]],
        [ "Queued upload submission faults", 0, [[ 10, "roots submission" ], [ 11, "noise submission" ],
          [ 12, "key upload submission" ], [ 13, "target upload submission" ]]],
        [ "Commitment readback faults", 1, [[ 14, "first commitment readback" ], [ 15, "second commitment readback" ]]],
      ]) {
        await copies(heading, faults("copies", readback, operations, op => op + " retains owners and original"));
      }
    });

    cppTest("Autolykos fused search admission and CUDA pipeline selection preserve overrides and fallback", (t) => {
      const state = expandedSycl("autolykos2/state.inc");
      const fixture = plainTempDir(t, "mom-autolykos-pipeline-");
      writeFiles(fixture, {
        "autolykos2-fused-policy.inc": extractBlocks(state, [
          "  static std::string device_hip_architecture(",
          "  static bool fused_search_device(",
          "  static bool nontemporal_rows_device(",
        ]),
      });
      writeEnvFlagParser(fixture);
      for (const [ name, flags ] of Object.entries({
        "linux-acpp-cuda": [ "-D__linux__", "-DMOM_SYCL_ADAPTIVECPP_CUDA" ],
        "linux-acpp-cuda-hip": [ "-D__linux__", "-DMOM_SYCL_ADAPTIVECPP", "-DMOM_SYCL_ADAPTIVECPP_CUDA",
          "-DMOM_SYCL_HAS_HIP", "-DMOM_TEST_ACPP_HIP=1" ],
        "linux-dpcpp-cuda": [ "-D__linux__", "-DMOM_SYCL_HAS_CUDA" ],
        "other-acpp-cuda": [ "-U__linux__", "-DMOM_SYCL_ADAPTIVECPP_CUDA" ],
        "other-dpcpp-cuda": [ "-U__linux__", "-DMOM_SYCL_HAS_CUDA" ],
        "acpp-hip": [ "-DMOM_SYCL_ADAPTIVECPP", "-DMOM_SYCL_HAS_HIP", "-DMOM_TEST_ACPP_HIP=1" ],
        "dpcpp-hip": [ "-DMOM_SYCL_HAS_HIP" ],
        "non-cuda": [],
      })) {
        runCpp(path.join(fixture, name), [ ...cpp17.O2, ...flags, "-I" + fixture,
          native("autolykos2-pipeline-selection.cpp") ], { timeout: FIXTURE_RUN_TIMEOUT });
      }
    });

    function runAutolykos(t, name, binary = name) {
      const fixture = plainTempDir(t, `mom-autolykos-${name}-`);
      runCpp(path.join(fixture, binary), [ "-std=c++17", "-O2", ...cppWarnings, "-Wno-unknown-pragmas", "-pedantic",
        "-I" + path.join(syclRoot, "autolykos2"), native(`autolykos2-${binary}.cpp`) ], { timeout: 10000 });
    }

    cppTest("Autolykos register-only index hash equals the byte-wise reference", t =>
      runAutolykos(t, "index", "index-words"));

    test("Battlemage Autolykos per-nonce search requires 16-wide sub-groups", () => {
      // Left to choose, the driver's compiler built the release's kernel at SIMD32 with 11,200 bytes of spill.
      assert.match(readSycl("autolykos2/autolykos2.cpp"),
        /parallel_for<AutolykosFusedSearchKernel>\(\s*range,\s*\[=\]\(sycl::nd_item<1> item\) MOM_REQD_SG_16 /);
    });

    cppTest("Autolykos table helpers: fast row digest, short no-table launches and the memory decision", (t) => {
      // Live jobs use the 7,646 MiB table of height 1,945,600 (from 2026-12-24) or larger. A benchmark on a smaller one
      // keeps the table on 8 GB cards whose live jobs recompute rows, and reports the table rate to the pool.
      const bench = require("../miner/algorithms").algorithmRecord("autolykos2").benchHeight ?? 0;
      assert.ok(bench >= 1945600, `the Autolykos2 benchmark height ${bench} is below the live table's`);
      runAutolykos(t, "table");
    });

    // The ordinary and AdaptiveCpp builds exercise the same selector against different available backends.
    function checkCudaSelection(fixture, sources, stdout, extra = []) {
      for (const [ name, ...defines ] of [
        [ "other-backend" ], [ "acpp-cuda", "-DMOM_SYCL_ADAPTIVECPP_CUDA=1" ], ...extra,
      ]) {
        assert.ok(name);
        runCpp(path.join(fixture, name), [ ...cpp17.O2, ...defines, ...sources ],
          { timeout: FIXTURE_RUN_TIMEOUT, stdout });
      }
    }

    cppTest("ZHash CUDA scheduling selection preserves canonical proofs, retries, and timing margins", (t) => {
      const state = expandedSycl("zhash/zhash.cpp");
      const session = expandedSycl("zhash/session.h");
      const layout = expandedSycl("zhash/session-layout.h");
      const fixture = plainTempDir(t, "mom-zhash-scheduling-");
      const files = {
        "reports.inc": extractCppBlock(layout, "enum class SessionStatus : std::uint8_t {") + ";\n" +
          extractCppBlock(session, "struct Solution {") + ";\n" +
          extractCppBlock(session, "struct RunReport {") + ";\n" +
          extractCppBlock(state, "struct ProfileTotals {") + ";\n",
        "set_cuda_partition.inc": extractCppBlock(session, "  void set_cuda_partition("),
      };
      for (const [ name, anchor ] of Object.entries({ same_solutions: "  static bool same_solutions(",
        run: "  RunReport run(", retry_safe: "  bool retry_safe(", compare_retry: "  void compare_retry(",
        select_cuda_schedule: "  RunReport select_cuda_schedule(",
        cuda_schedule_override: "  static int cuda_schedule_override(",
        create_fast_session: "  void create_fast_session(" })) {
        files[`${name}.inc`] = extractCppBlock(state, anchor).replaceAll("std::chrono::", "fixture_clock::");
      }
      writeFiles(fixture, files);
      checkCudaSelection(fixture, [ "-I" + fixture, native("zhash-schedule-selection.cpp") ],
        "PASS actual-source ZHash scheduling selection\n");
    });

    cppTest("Equihash 192,7 CUDA arena selection compares full proofs and preserves fault boundaries", (t) => {
      const session = expandedSycl("equihash192-7/session.h");
      const { fixture, source } = cppFixture(t, "mom-e192-arena-selection-", "equihash192-7-arena-selection.cpp", "probe", "fixture.cpp");
      writeEnvFlagParser(fixture);
      writeFiles(fixture, Object.fromEntries([ "run_with_cache", "select_cuda_arena" ].map((name) => [
        `${name}.inc`,
        extractCppBlock(session, `  std::vector<Solution> ${name}(`).replaceAll("std::chrono::", "fixture_clock::"),
      ])));
      // The oneAPI worker also compiles Battlemage's tiled Hybrid layout.
      checkCudaSelection(fixture, [ source ], "PASS actual-source Equihash 192,7 arena selection\n",
        [[ "oneapi", "-DMOM_EQUIHASH192_7_TILED_ARENA" ]]);
    });

    function hitDefinitions() {
      const hits = readSycl("pow-hits.h");
      return extractBetween(hits, "template <typename Word = uint8_t>", "// Claim the next hit slot") +
        hits.slice(hits.indexOf("// Copy completed hits"));
    }

    function computeCatch(execution) {
      const catchStart = execution.indexOf("      } catch (...) {", execution.indexOf("switch (m_dev)"));
      const catchEnd = execution.indexOf("      if (loop_stats)", catchStart);
      assert.ok(catchStart > 0 && catchEnd > catchStart);
      return execution.slice(catchStart, catchEnd);
    }

    // C29 and C30 exercise the same Core dispatch and accounting boundary.
    function graphExecutionFiles(execution) {
      return {
        "active-guard.inc": extractBetween(execution, "    if (!m_has_fn) {", "\n    { // A compute function is active"),
        "dispatch.inc": extractBetween(execution, "        case DEV::C29_GPU:", "        case DEV::PROGPOW_GPU:"),
        "compute-catch.inc": computeCatch(execution),
        "accounting.inc": extractBetween(execution, "      uint64_t completed = m_batch;", "      if (is_hit_list_gpu_dev(m_dev)) {"),
      };
    }

    cppTest("Octopus DAG faults propagate without light-search fallback", async (t) => {
      const octopus = expandedSycl("octopus/octopus.cpp");
      const ethashDag = readSycl("ethash-dag.inc"), execution = readRepo("native/core/execution.inc");
      const library = readSycl("lib-internal.h");
      const callerStart = octopus.indexOf("int octopus(unsigned");
      assert.ok(callerStart > 0);
      const { fixture, source, executable } = cppFixture(
        t, "mom-octopus-dag-fault-", "octopus-dag-fault.cpp", "octopus_dag_fault");
      writeEnvFlagParser(fixture);
      writeTransferGuard(fixture, library);
      fs.copyFileSync(path.join(syclRoot, "octopus/validation.h"), path.join(fixture, "validation.inc"));
      writeFiles(fixture, {
        "state.inc": extractBlocks(octopus, [ "  void ensure_dag(", "  void ensure_epoch(" ], "\n") + "\n",
        "generate-dag.inc": extractCppBlock(ethashDag, "void generate_ethash_dag("),
        "usm.inc": extractCppBlock(library, "class UsmPtr {") + ";\n" +
          extractCppBlock(library, "inline void mom_clear_async_errors("),
        "result.inc": hitDefinitions() + "using Result = PowHits<>;\n",
        "caller.inc": octopus.slice(callerStart),
        "compute-catch.inc": computeCatch(execution),
      });
      compileCpp(executable, [ ...cpp17.O2, "-DMOM_SYCL_PORTABLE_OPENCL=1", "-I", path.join(repoRoot, "native"), source ]);
      const group = probeGroups(t, executable, "PASS actual-source Octopus DAG fault boundary\n");
      for (const [ scalar, layout ] of [ "Batched", "Scalar" ].entries()) {
        const label = layout.toLowerCase() + ": ";
        await group(layout + " DAG allocation and availability", [
          ...[ "full DAG/cache/release", "unsupported memory", "null allocation" ]
            .map((mode, id) => [ label + mode, id, 0, scalar ]),
          ...exceptionNames.map((error, kind) => [ label + "allocation " + error, kind + 3, kind, scalar ]),
        ]);
        const operations = [ "first build", "second build", "first completion", "second completion",
          "unresolved memory query", "completion fault plus cleanup wait fault" ];
        await group(layout + " DAG build, completion, and memory query", operations.flatMap((mode, offset) =>
          exceptionNames.map((error, kind) => [ `${label}${mode}: ${error}`, offset + 6, kind, scalar ])));
      }
    });

    cppTest("Etchash submitted probe faults do not select a fallback search", async (t) => {
      const state = readSycl("etchash/state.inc"), entry = readSycl("etchash/etchash.cpp");
      const device = readSycl("etchash/device.inc");
      const library = readSycl("lib-internal.h");
      const { fixture, source, executable } = cppFixture(
        t, "mom-etchash-probe-fault-", "etchash-probe-fault.cpp", "etchash_probe_fault");
      writeTransferGuard(fixture, library);
      writeFiles(fixture, {
        "probe.inc": extractBetween(state, "  bool use_inline_pair()", "  explicit State("),
        "result.inc": hitDefinitions() +
          extractCppBlock(device, "struct EtchashResult : PowHits<> {") + ";",
        "selection.inc": extractBetween(entry, "    sycl_wait_and_throw(state.use_inline_pair()", "\n  } else {"),
        "commit.inc": extractBetween(entry, "  const int hits = mom_take_pow_hits", "\n}"),
      });
      compileCpp(executable, [ ...asanFixtureFlags, source ]);
      const group = probeGroups(t, executable, "PASS actual-source Etchash probe fault boundary\n");
      const faults = (scenario, name, stage = 0) =>
        exceptionNames.map((error, kind) => [ `${name}: ${error}`, scenario, stage, kind ]);
      await group("Healthy probe selection", [
        ...[ "numeric match", "output mismatch", "mix mismatch", "count mismatch" ]
          .map((name, scenario) => [ name, scenario, 0, 0 ]),
        [ "forced noinline", 13, 0, 0 ], [ "forced inline", 14, 0, 0 ],
      ]);
      await group("Allocation availability and exceptions", [ 1, 2, 3, 4, 5 ].flatMap(stage => [
        [ `allocation ${stage} null`, 4, stage, 0 ], ...faults(5, `allocation ${stage}`, stage),
      ]));
      await group("Host copies and transfer completion", [
        ...exceptionNames.flatMap((error, kind) =>
          [ 1, 2, 3 ].map(stage => [ `copy ${stage}: ${error}`, 6, stage, kind ])),
        ...faults(7, "copy completion"),
      ]);
      await group("Inline and reference kernel submission/completion", [
        ...faults(8, "inline submit"), ...faults(9, "inline completion"),
        ...faults(10, "reference submit"), ...faults(11, "reference completion"),
      ]);
      await group("Fault preservation across cleanup", [
        ...faults(12, "reference fault plus cleanup fault"), ...faults(15, "successful probe cleanup"),
      ]);
    });

    cppTest("Nexa staged fields preserve fallback arithmetic and reflected target admission", async (t) => {
      const root = path.join(syclRoot, "nexapow");
      const pipeline = readSycl("nexapow/sycl-pipeline.inc");
      const boundary = "// Precompute SHA blocks";
      assert.equal(pipeline.split(boundary).length, 2);
      const fixture = plainTempDir(t, "mom-nexa-fields-");
      const layout = extractBetween(pipeline, "constexpr uint32_t table_bits(",
        "// Gather the requested affine generator-table entry", { uniqueStart: true });
      const curve = extractBetween(pipeline, "inline CurvePoint infinity()",
        "// Store a staged curve point", { uniqueStart: true });
      const fields = pipeline.slice(0, pipeline.indexOf(boundary)) + "} // namespace sycl_pipeline\n";
      writeFiles(fixture, {
        "nexapow_field_gate.inc": extractCppBlock(pipeline, "inline __attribute__((always_inline)) bool field_uses_8x32()"),
        "nexapow_curve_layout.inc": layout,
        "nexapow_fields.inc": fields,
        "nexapow_curve.inc": curve,
      });
      const variants = {
        ordinary: [], hip: [ "MOM_SYCL_HAS_HIP" ],
        "acpp-hip": [ "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_HAS_HIP" ],
        "acpp-host": [ "TEST_NEXAPOW_ACPP_HOST" ],
        "acpp-forced-portable": [ "TEST_NEXAPOW_ACPP_HOST", "MOM_NEXAPOW_FORCE_PORTABLE" ],
        "dpcpp-host": [ "MOM_NEXAPOW_SYCL_NATIVE_FIELD" ],
      };
      const build = (binary, defines) => buildNative(fixture, "nexapow-field-arithmetic", {
        flags: [ ...cpp17.O2, "-UNDEBUG", ...defines.map(value => "-D" + value) ], timeout: 60000, binary, include: [ root ],
      });
      for (const [ name, defines ] of Object.entries(variants)) {
        await t.test(name, () => expectRun(build(name, defines), [], {
          timeout: 10000, stdout: "Nexa field fallback: 52 arithmetic cases; 960 reflected admission cases passed\n",
        }));
      }
      // The deferred-y additions against the plain ones and the reference multiple: each mutation of the deferred
      // form, in the 10x26 (ordinary) and 9x29 (acpp-hip) fields, must fail.
      const mutations = {
        "carried y": [ "b = affine_y;", "b = affine_x;", [ "ordinary", "acpp-hip" ]],
        "dropped b": [ "field_add_table(b, affine_y)", "affine_y", [ "ordinary", "acpp-hip" ]],
        "pair seed": [ "if constexpr (DeferY) b = field_from_u256(first.y);", "", [ "ordinary", "acpp-hip" ]],
        "restore": [ "result.y = field_sub(result.y, field_mul(b, result.zzz));", "", [ "ordinary", "acpp-hip" ]],
        "pair y": [ "DeferY ? field_mul(r, field_sub(xhh, x)) :", "DeferY ? field_mul(r, field_sub(x, xhh)) :",
          [ "ordinary" ]],
        "t sign": [ "point.y = field_mul(r, field_sub(v, point.x));", "point.y = field_mul(r, field_sub(point.x, v));",
          [ "ordinary", "acpp-hip" ]],
        "table sum": [ "return field_sub(a, field_sub(field_zero(), b));", "return field_sub(a, b);",
          [ "ordinary" ]],
        "9x29 table sum": [ "result.n[i] = a.n[i] + b.n[i];", "result.n[i] = a.n[i] + (b.n[i] >> 1);", [ "acpp-hip" ]],
        "x-only peel": [ "const uint32_t rows = PeelX ? last : layout.total_rows;",
          "const uint32_t rows = layout.total_rows;", [ "dpcpp-host" ]],
        "x-only b": [ "field_add_table(affine_y, b)", "field_add_table(b, b)", [ "dpcpp-host" ]],
        "x-only sum": [ "field_mul(field_sub(point.x, field_sub(field_zero(), u)), d)",
          "field_mul(field_sub(point.x, u), d)", [ "dpcpp-host" ]],
        "x-only zz": [ "point.zz = field_mul(point.zz, d);", "point.zz = field_square(d);", [ "dpcpp-host" ]],
        "9x29 x": [ "2u * kNegate[i] + b.n[i] - 2u * c.n[i]", "2u * kNegate[i] - b.n[i] - 2u * c.n[i]",
          [ "acpp-hip" ]],
      };
      for (const [ mutation, [ from, to, targets ]] of Object.entries(mutations)) {
        await t.test(`deferred-y mutation: ${mutation}`, () => {
          const inCurve = curve.includes(from);
          assert.ok(inCurve || fields.includes(from), from);
          writeFiles(fixture, {
            "nexapow_fields.inc": inCurve ? fields : fields.split(from).join(to),
            "nexapow_curve.inc": inCurve ? curve.split(from).join(to) : curve,
          });
          for (const name of targets) {
            const defines = variants[name];
            assert.ok(defines, name);
            expectRun(build(`${name}-mutant`, defines), [], {
              timeout: 10000, status: 1, stderr: /deferred-y addition mismatch/u,
            });
          }
        });
      }
    });

    cppTest("NexaPoW submitted faults abort without fallback and do not latch failed setup", (t) => {
      const host = expandedSycl("nexapow/nexapow.cpp");
      const pipeline = readSycl("nexapow/sycl-pipeline.inc"), library = readSycl("lib-internal.h");
      const probe = readSycl("nexapow/validation.cpp"), nvidiaFeatures = readSycl("nvidia-features.h");
      const { fixture, source, executable } = cppFixture(t, "mom-nexapow-fault-", "nexapow-fault.cpp", "nexapow_fault");
      writeFiles(fixture, {
        "search-prefix.inc": extractBetween(pipeline, "class NexaPowSyclSearch {", "  uint32_t search(", { uniqueStart: true }),
        "hip-tuning.inc": extractCppBlock(readSycl("hiprtc-api.h"), "inline bool hip_tuning_enabled("),
        "l2-gate.inc": extractBetween(pipeline, "constexpr int kL2TableSm", "class NexaPowSyclSearch {", { uniqueStart: true }),
        "nvidia-gates.inc": extractBlocks(nvidiaFeatures, [
          "constexpr bool prefers_nexapow_deferred_y(", "constexpr bool prefers_nexapow_glv(",
          "constexpr bool prefers_nexapow_peeled_nonce(",
        ], "\n"),
        "probe.inc": extractBetween(probe, "void nexapow_test_sha256d_49(", "\n} // namespace mom_nexapow", { uniqueStart: true }),
        // The full parameter list selects the SYCL overload among the preprocessor alternatives.
        "caller.inc": extractCppBlock(host, "int nexapow(unsigned, uint32_t, const uint8_t* input, " +
          "unsigned input_size, uint8_t* output, uint8_t*, uint64_t* pnonce, const uint8_t* target, " +
          "const uint8_t*, unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev)"),
        "caller-support.inc": extractBetween(host, "struct Result {", "\nstatic constexpr uint8_t", { uniqueStart: true }) + "\n" +
          extractBetween(host, "inline bool np_equal(", "\n#ifndef MOM_NEXAPOW_HOST_TEST", { uniqueStart: true }),
        "cleanup.inc": extractBetween(library, "inline void sycl_log_cleanup_exception(", "sycl::device get_dev(", { uniqueStart: true }),
      });
      const result = runCpp(executable, [ ...cpp17.O0, ...asanFlags, "-I", syclRoot, source ]);
      assertMatches(result.stdout, [ /^# tests 300$/m, /^# pass 300$/m, /^# fail 0$/m, /^# skipped 0$/m ]);
    });

    cppTest("C30 asynchronous completion faults stop solver stages and Core commits", async (t) => {
      const c30 = readSycl("c30/c30.cpp"), execution = readRepo("native/core/execution.inc"), library = readSycl("lib-internal.h");
      const entryStart = c30.indexOf("int c30(unsigned,");
      assert.ok(entryStart > 0);
      const { fixture, source, executable } = cppFixture(t, "mom-c30-async-fault-", "c30-async-fault.cpp", "c30_async_fault");
      writeEnvFlagParser(fixture);
      fs.copyFileSync(path.join(syclRoot, "c30/types.h"), path.join(fixture, "c30-types.inc"));
      fs.copyFileSync(path.join(repoRoot, "native/job-boundary.h"), path.join(fixture, "job-boundary.inc"));
      writeFiles(fixture, {
        "solver.inc": extractBetween(c30, "struct Solver {", "\n} // namespace mom_c30"),
        "entry.inc": c30.slice(entryStart),
        "cleanup.inc": extractBetween(library, "inline void sycl_log_cleanup_exception(", "sycl::device get_dev(") +
          extractCppBlock(library, "inline sycl::async_handler mom_sycl_async_rethrow(") + "\n",
        ...graphExecutionFiles(execution),
        "nonce-commit.inc": extractBetween(execution, "      if (m_dev == DEV::C30_GPU) {", "      if (m_shape.nonce_bytes == 4) {"),
      });
      compileCpp(executable, [ ...asanFixtureFlags, "-I", path.join(repoRoot, "native"), source ]);
      const passLine = "PASS actual-source C30 asynchronous completion boundary\n";
      const group = probeGroups(t, executable, passLine);
      const errors = [ "one SYCL", "multiple SYCL", "non-SYCL" ];
      for (const [ layout, prefix ] of [ "Wide", "Packed" ].entries()) {
        const shape = prefix.toLowerCase();
        for (const [ owner, entry ] of [ "entry", "Core" ].entries()) {
          const label = `${entry} ${shape}: `;
          const heading = (owner ? "Core " : "Entry ") + shape + ": ";
          const faults = (start, stages) => stages.flatMap((stage, index) =>
            errors.map((error, kind) => [ `${label}${stage}: ${error}`, kind + 1, start + index, layout, owner ]));
          await group(heading + "seed, trim, count, and compact", [
            [ label + "empty asynchronous error lists", 0, 0, layout, owner ],
            ...faults(1, [ "seed", "trim", "count readback", "compact" ]),
          ]);
          await group(heading + "readbacks and recovery",
            faults(5, [ "compact readback", "edge readback", "recovery", "nonce readback" ]));
        }
        await t.test(`${prefix} next seed and handoff depth`, () =>
          expectRun(executable, [ "pipeline", String(layout) ], { stdout: passLine }));
        if (!layout) {
          await t.test("stage profile", () => expectRun(executable, [ "profile" ], {
            stdout: passLine,
            stderr: new RegExp("^\\[c30-profile\\] low_memory=0 .*\n\\[c30-profile\\] 64 graphs, " +
              "64 recoveries, [0-9.]+ trim rounds, [0-9]+ k edges to the host, ms per graph: period [0-9.]+, outside solve [0-9.-]+; seed [0-9.]+ round 0 .* recovery [0-9.]+\n$"),
          }));
        }
        for (const overflow of [ 1, 64, 2048, 2049 ]) {
          await t.test(`${prefix} seed overflow ${overflow}`, () =>
            expectRun(executable, [ "overflow", String(overflow), String(layout) ], { stdout: passLine }));
        }
        const copyGroup = probeGroups(t, executable, passLine, 5000);
        for (const [ title, copies, label, secondary, ...args ] of [
          [ "deferred-copy lifetime", [ 2, 6 ], shape + " deferred copy", " with secondary cleanup fault" ],
          [ "accepted readback faults", [ 3, 4, 7 ], "copy", " with cleanup fault", "after-enqueue" ],
        ]) {
          const rows = [];
          for (const copy of copies) {
            for (const [ kind, error ] of exceptionNames.entries()) {
              const name = `${label} ${copy}: ${error}`;
              rows.push([ name, "copies", copy, kind, 0, layout, ...args ],
                [ name + secondary, "copies", copy, kind, 1, layout, ...args ]);
            }
          }
          await copyGroup(`${prefix} ${title}`, rows);
        }
      }
    });

    cppTest("C29 loop telemetry distinguishes graph starts from empty-input polls", (t) => {
      const loopStats = extractCppBlock(readRepo("native/core/execution.inc"), "struct LoopStats {");
      runProbe(plainTempDir(t, "mom-c29-loop-stats-"), "loop_stats",
        `#include <cstdint>\nusing std::uint64_t;\n${loopStats};
int main() {
  LoopStats stats;
  stats.record_c29(64, 0);
  stats.record_c29(0, 0);
  stats.record_c29(64, 1);
  stats.record_c29(0, -1);
  stats.record_c29(0, 2);
  if (stats.c29_input_graphs != 1 || stats.c29_empty_polls != 1 || stats.c29_proofs != 1 ||
      stats.c29_drained != 1 || stats.c29_other != 1 || !stats.has_c29_activity()) return 1;
  LoopStats reset{};
  if (reset.has_c29_activity() || reset.c29_input_graphs || reset.c29_empty_polls ||
      reset.c29_proofs || reset.c29_drained || reset.c29_other) return 2;
  return 0;
}\n`, debugProbe);
    });

    cppTest("C29 profile mode samples once and keeps host timing separate from device event profiling", (t) => {
      const state = readSycl("c29/state.inc"), library = readSycl("lib-internal.h");
      // Stub only the SYCL device/event surface; count timestamp queries to observe device profiling.
      const { source, executable } = writeCppProbe(plainTempDir(t, "mom-c29-profile-mode-"), "profile_mode",
        `#include <atomic>
#define MOM_TEST_CUSTOM_DEVICE
#define MOM_TEST_CUSTOM_EVENT
#include "fault-harness.h"
namespace sycl {
namespace info {
namespace platform { struct name {}; }
namespace event_profiling { struct command_start {}; struct command_end {}; }
}
struct platform { template <typename T> std::string get_info() const { return "platform"; } };
struct device {
  template <typename T> std::string get_info() const { return "device"; }
  platform get_platform() const { return {}; }
};
struct event {
  static int queries;
  template <typename T> uint64_t get_profiling_info() const { ++queries; return 0; }
};
int event::queries = 0;
}
constexpr unsigned COMPUTE_THREADS = 1;
static uint64_t mom_now_us() { return 0; }
static uint32_t c29_seed_local_size() { return 64; }
static uint32_t c29_seed_blocks_per_item() { return 4; }
${extractBlocks(library, [ "inline bool mom_parse_env_ulong(", "inline bool mom_parse_env_u32(" ], "\n")}
${extractCppBlock(state, "enum class C29ProfileMode {")};
${extractCppBlock(state, "static C29ProfileMode c29_profile_mode()")}
${extractCppBlock(library, "inline double mom_event_ms(")}
${extractCppBlock(state, "struct C29ProfileEvent {")};
${extractCppBlock(state, "struct C29Profile {")};
int main() {
  const C29ProfileMode mode = c29_profile_mode();
  // Three graphs: one of them, or none, is sampled.
  std::string enabled;
  size_t events = 0;
  for (uint64_t graph = 0; graph < 3; ++graph) {
    C29Profile profile(1, graph, 32, sycl::device{}, 1);
    profile.mark("probe");
    profile.add_event("seed", sycl::event{});
    profile.print_events();
    enabled += profile.enabled ? '1' : '0';
    events += profile.events.size();
  }
  setenv("MOM_C29_PROFILE", mode == C29ProfileMode::device ? "0" : "1", 1);
  if (c29_profile_mode() != mode) return 3;
  std::fprintf(stderr, "mode=%s enabled=%s events=%zu queries=%d\\n",
               mode == C29ProfileMode::disabled ? "disabled" : mode == C29ProfileMode::host ? "host" : "device",
               enabled.c_str(), events, sycl::event::queries);
  return 0;
}
`);
      compileCpp(executable, [ ...cpp17.O0, source ], 30000);
      const disabled = "mode=disabled enabled=000 events=0 queries=0\n";
      const host = "mode=host enabled=100 events=0 queries=0\n";
      const device = "mode=device enabled=100 events=1 queries=2\n";
      const third = "mode=device enabled=001 events=1 queries=2\n";
      for (const [ name, value, expected ] of [
        [ "unset", undefined, disabled ], [ "empty", "", disabled ], [ "zero", "0", disabled ],
        [ "leading zero", "0legacy", disabled ], [ "host", "host", host ], [ "device numeric", "1", device ],
        [ "device third graph", "3", third ],
        [ "device past the graphs", "9", "mode=device enabled=000 events=0 queries=0\n" ],
        [ "legacy normal", "normal", device ], [ "legacy flag", "legacy", device ], [ "other nonzero", "other", device ],
      ]) {
        const env = { ...process.env };
        if (value === undefined) { delete env["MOM_C29_PROFILE"]; } else { env["MOM_C29_PROFILE"] = value; }
        const result = expectRun(executable, [], { env, timeout: 5000, stderr: expected });
        // Host and device modes both emit bounded host timing marks; disabled mode prints nothing.
        const sampled = /enabled=\d*1/.test(expected);
        assert.equal(result.stdout.includes("[c29-profile] host probe"), sampled, `${name}: host timing`);
        assert.equal(result.stdout.includes("[c29-profile] device seed"), sampled && expected !== host,
          `${name}: device timestamps`);
      }
    });

    cppTest("C29 submitted graph faults propagate before cycle search or accounting", async (t) => {
      const search = readSycl("c29/search.inc"), entry = readSycl("c29/c29.cpp");
      const state = readSycl("c29/state.inc"), trim = readSycl("c29/trim.inc");
      const execution = readRepo("native/core/execution.inc"), library = readSycl("lib-internal.h");
      const completeSearch = search.slice(search.indexOf("static C29PendingGraph submit_c29_graph("));
      assert.ok(completeSearch.startsWith("static C29PendingGraph submit_c29_graph("));
      assert.equal(completeSearch.split("std::async(").length, 2);
      const fixtureSearch = (text) => text.replace("std::async(", "TestAsync(")
        .replace("std::vector<sycl::uint2> trimmed_edges", "GraphEdges trimmed_edges") + "\n#include \"entry.inc\"\n";
      const { fixture, source, executable } = cppFixture(
        t, "mom-c29-submitted-fault-", "c29-submitted-fault.cpp", "c29_submitted_fault");
      writeEnvFlagParser(fixture);
      fs.copyFileSync(path.join(syclRoot, "c29/cycle.h"), path.join(fixture, "cycle.inc"));
      fs.copyFileSync(path.join(repoRoot, "native/job-boundary.h"), path.join(fixture, "job-boundary.inc"));
      // The stubs keep the real buffer bindings and the real tail from the trim kernels on: the host-slot publish
      // kernel runs in the fixture's in-order device model, after a tail that leaves graph `trims` in the buffers.
      const bindings = readSycl("c29/seed.inc").split("\n").filter((line) => line.includes("= c29_buffers.buffer_trimmed_edge"));
      assert.equal(bindings.length, 2);
      const tail = trim.slice(trim.indexOf("profile.add_event(\"tail\", tail_event);"));
      assert.ok(tail.startsWith("profile.add_event(") && tail.includes("sycl::event graph_done = tail_event;"));
      const body = extractCppBlock(entry, "int c29(");
      const trimInc = "++trims;\nif (mode == 3) inject();\nconst sycl::event tail_event = queue_fixture_tail(c29_buffers);\n" + tail;
      writeFiles(fixture, {
        "cleanup.inc": extractBetween(library, "inline void sycl_log_cleanup_exception(", "sycl::device get_dev("),
        "search.inc": fixtureSearch(completeSearch),
        "entry.inc": body,
        "result-state.inc": extractBetween(state, "struct C29QueuedSolution {", "#if defined(_WIN32) && defined(MOM_SYCL_HAS_HIP)"),
        "pipeline-state.inc": extractBetween(state, "struct C29SearchCompletionGuard {", "struct C29State {"),
        "activate.inc": state.slice(state.indexOf("static void c29_activate_job(")),
        "seed.inc": bindings.join("\n") + "\n++seeds;\nif (mode == 2) inject();\n",
        "trim.inc": trimInc,
        ...graphExecutionFiles(execution),
      });
      const buildC29 = () => compileCpp(executable, [ ...cpp17.O2, "-I", path.join(repoRoot, "native"), source ]);
      buildC29();
      const passPattern = /PASS actual-source C29 submitted fault boundary\n$/;
      const modes = [ "valid graph", "device lookup", "seed submission", "trim submission",
        "tail completion", "count readback", "edge readback", "legacy thread-start failure" ];
      // Host slots read graphs from host memory (no queued readback to fault); run-ahead lets the device finish the
      // next graph before the host reads the previous one. Devices without host USM read each graph from its buffers.
      const routes = [[ "host slots", 0, 0 ], [ "host slots, device ahead", 0, 1 ], [ "buffers", 1, 0 ],
        [ "host slots by copies", 2, 0 ], [ "host slots by copies, device ahead", 2, 1 ]];
      for (const proof of [ 32, 42 ]) {
        await t.test("Proof size " + proof, { concurrency: false }, async (proofTest) => {
          for (const owner of [ 0, 1 ]) {
            for (const [ routeName, route, ahead ] of routes) {
              for (const [ mode, name ] of modes.entries()) {
                if (route !== 1 && (mode === 5 || mode === 6)) { continue; }
                await proofTest.test(`${owner ? "Core" : "entry"} proof${proof}, ${routeName}: ${name}`,
                  () => expectRun(executable, [ mode, proof, owner, route, ahead ], { stdout: passPattern }));
              }
            }
          }
        });
      }
      await t.test("Proof recovery completion", { concurrency: false }, async (recoveryTest) => {
        for (const proof of [ 32, 42 ]) {
          for (const [ mode, name ] of [[ 8, " waits before readback" ], [ 9, " fault preserves output" ],
            [ 10, " uses the cached device" ]]) {
            await recoveryTest.test("proof" + proof + name,
              () => expectRun(executable, [ mode, proof, 0, 0, 0 ], { stdout: passPattern }));
          }
        }
        const wait = "sycl_wait_and_throw(recovery_event, state.device);";
        assert.ok(entry.includes(wait));
        for (const [ replacement, mode, stderr ] of [
          [ "(void)recovery_event;", 8, /recovery readback bypassed the low-CPU completion boundary/ ],
          [ "sycl_wait_and_throw(recovery_event, compute_queue.get_device());", 10, /recovery fault was swallowed/ ],
        ]) {
          writeFiles(fixture, { "entry.inc": body.replace(wait, replacement) });
          buildC29();
          expectRun(executable, [ mode, 32, 0, 0, 0 ], { status: 1, stderr });
        }
        const move = "trimmed_edges = std::move(trimmed_edges),";
        assert.ok(completeSearch.includes(move));
        writeFiles(fixture, { "entry.inc": body, "search.inc": fixtureSearch(completeSearch.replace(move, "")) });
        buildC29();
        expectRun(executable, [ 0, 32, 0, 0, 0 ], { status: 1, stderr: /cycle thread copied the retired graph/ });
        writeFiles(fixture, { "search.inc": fixtureSearch(completeSearch) });
      });

      await t.test("Pipelined graph controls", { concurrency: false }, async (controlTest) => {
        // Each control breaks one rule of the queued-graph handoff; the fixture must catch it on that route.
        const slot = "      const unsigned slot = state.next_slot;";
        const toggle = "      state.next_slot ^= 1u;\n";
        const gate = "const bool pipeline = pipeline_requested && state.outputs[0].count;";
        const publish = "graph_done = compute_queue.submit(";
        for (const anchor of [ slot, toggle, gate ]) { assert.ok(body.includes(anchor), anchor); }
        assert.ok(trimInc.includes(publish));
        const controls = [
          [ "read before the next graph is queued", "entry.inc", body.replace(slot, "      finish_pending();\n" + slot),
            [ 0, 32, 0, 0, 0 ], /a graph was read before the next graph was queued/ ],
          [ "one host slot", "entry.inc", body.replace(toggle, ""), [ 0, 32, 0, 0, 1 ],
            /a graph was searched with another graph's edges/ ],
          [ "queued graphs without host slots", "entry.inc",
            body.replace(gate, "const bool pipeline = pipeline_requested;"),
            [ 0, 32, 0, 1, 0 ], /the first graph was not left queued \(host slots\) or read \(buffers\)/ ],
          [ "host slot read after the tail only", "trim.inc", trimInc.replace(publish, "(void)compute_queue.submit("),
            [ 0, 32, 0, 0, 0 ], /valid cycle\/legacy thread-start result changed/ ]];
        for (const [ name, file, broken, args, stderr ] of controls) {
          await controlTest.test(name, () => {
            writeFiles(fixture, { [file]: broken });
            try { buildC29(); } finally { writeFiles(fixture, { [file]: file === "trim.inc" ? trimInc : body }); }
            expectRun(executable, args, { status: 1, stderr });
          });
        }
      });
    });

    // Each probe compiles the real parser and transfer guard. Entry uploads also call mom_usm_upload().
    function transferFixture(t, prefix, { file = "host-transfer-fault.cpp", copy, upload } = {}) {
      const library = readSycl("lib-internal.h");
      const extra = upload ? extractBetween(library, "inline void mom_usm_upload(", "// Monotonic milliseconds") : "";
      const probe = cppFixture(t, prefix, file, "probe", copy);
      writeEnvFlagParser(probe.fixture);
      writeTransferGuard(probe.fixture, library, extra);
      const buildAsan = (name, flags, timeout) =>
        compileCpp(path.join(probe.fixture, name), [ ...asanFixtureFlags, ...flags, probe.source ], timeout);
      return { ...probe, library, buildAsan };
    }

    cppTest("HooHash and Beam nested readbacks retain local owners through faults", (t) => {
      const hoo = readSycl("hoohash/hoohash.cpp"), beam = readSycl("beamhash3/beamhash3.cpp");
      const results = [ ...hoo.matchAll(/Result result;\s+MomSyclHostTransferGuard result_transfer[^\n]+\n\s*sycl_wait_and_throw\(state\.queue\.memcpy\(&result\.offset,[^\n]+/g) ];
      assert.equal(results.length, 1, "the mining readback needs local ownership");
      const digests = [ ...hoo.matchAll(/std::vector<uint8_t> digests\([^\n]+\n\s*MomSyclHostTransferGuard digest_transfer[^\n]+\n\s*sycl_wait_and_throw\(state\.queue\.memcpy\(digests\.data\(\),[^\n]+/g) ];
      assert.equal(digests.length, 1, "the test digest readback needs local ownership");
      const routes = [
        ...results.map(match => ({ id: 1, entry: match[0] })),
        ...digests.map(match => ({ id: 1, entry: match[0].replace("std::vector", "TrackedVector") })),
        { id: 2, entry: extractBetween(beam, "std::vector<uint32_t> ns(NBUCKETS);", "for (uint32_t v : ns)")
          .replace("std::vector", "TrackedVector") },
      ];
      const { fixture, source, executable } = transferFixture(
        t, "mom-nested-local-readback-", { file: "nested-readback-lifetime.cpp", copy: "readback.cpp" });
      for (const route of routes) {
        const guard = /\s*MomSyclHostTransferGuard (?:result_transfer|digest_transfer|bucket_count_transfer)[^\n]+\n/;
        assert.match(route.entry, guard);
        for (const fixed of [ false, true ]) {
          writeFiles(fixture, { "entry.inc": fixed ? route.entry : route.entry.replace(guard, "\n") });
          compileCpp(executable, [ ...cpp17.O1, "-DMOM_NESTED_ROUTE=" + route.id, source ]);
          for (const [ fault, secondary ] of [[ 0, 0 ], [ 1, 0 ], [ 1, 1 ], [ 2, 0 ], [ 2, 1 ]]) {
            checkControl(executable, [ fault, secondary ], !fixed && fault, /^PASS nested readback route=/,
              /nested readback left an accepted copy pending/, 5000);
          }
        }
      }
    });

    cppTest("GPU cache uploads retain local sources through faults", async (t) => {
      const { fixture, source, executable } = transferFixture(
        t, "mom-cache-upload-lifetime-", { file: "cache-upload-lifetime.cpp" });
      const removeGuards = /^ *MomSyclHostTransferGuard[^\n]+\n/gm;
      const wala = { file: "walahash/walahash.cpp", owner: "    uint8_t matrix[4096];",
        start: "    MomSyclHostTransferGuard matrix_transfers(",
        end: "    std::memcpy(state.matrix_seed, input, 32);", shared: false };
      const routes = [
        { ...wala, name: "Wala matrix" }, { ...wala, name: "Wala tiled matrix", tiled: true },
        { name: "Ethash light cache", file: "ethash-dag.inc", owner: "inline void upload_ethash_light_cache(",
          start: "  MomSyclHostTransferGuard transfers(", end: "\n}", shared: true },
        { name: "FishHash", file: "fishhash/state.inc", owner: "    std::vector<uint64_t> hcache;",
          start: "    MomSyclHostTransferGuard host_cache_transfers(",
          end: "    if (log)", shared: true },
        { name: "Octopus points", file: "octopus/state.inc",
          owner: "    std::array<uint32_t, POLYNOMIAL_SIZE> host_points;",
          start: "    MomSyclHostTransferGuard host_points_transfers(",
          end: "    std::memcpy(points_header.data(), next_header, HASH_LEN);", shared: true },
        { name: "Verthash", file: "verthash/verthash.cpp", owner: "    std::vector<Uint2> host;",
          start: "    MomSyclHostTransferGuard host_data_transfers(",
          end: "\n  }\n};", shared: true },
        { name: "Verthash lines", file: "verthash/verthash.cpp", owner: "    std::vector<Uint2> slice(",
          start: "    MomSyclHostTransferGuard line_transfers(",
          end: "\n  }\n", shared: false },
      ];
      for (const route of routes) {
        await t.test(route.name, { concurrency: false }, () => {
          const entrySource = readSycl(route.file);
          const owner = entrySource.indexOf(route.owner);
          const guard = entrySource.indexOf(route.start, owner);
          assert.ok(owner >= 0 && guard > owner, route.file + ": source owner must precede guard");
          const end = entrySource.indexOf(route.end, guard);
          assert.ok(end > guard, route.file + ": upload span end");
          const entry = entrySource.slice(guard, end);
          assert.ok(entry.includes("queue.memcpy"), route.name + ": extracted copy");
          assert.ok(entry.includes("MomSyclHostTransferGuard"), route.name + ": extracted guard");
          const baseline = entry.replace(removeGuards, "");
          assert.notEqual(baseline, entry, route.name + ": negative control removed no guard");
          for (const fixed of [ false, true ]) {
            writeFiles(fixture, { "cache_scope.inc": fixed ? entry : baseline });
            compileCpp(executable, [ ...cpp17.O1,
              "-DMOM_CACHE_GUARDED=" + Number(fixed), "-DMOM_CACHE_HAS_SHARED=" + Number(route.shared),
              "-DMOM_CACHE_WALA_TILED=" + Number(Boolean(route.tiled)),
              ...(route.tiled ? [ "-DWALAHASH_ESIMD=1" ] : []), source ]);
            checkControl(executable, [], !fixed,
              "PASS actual-source cache upload lifetime and exception preservation\n",
              "FAIL accepted cache upload outlived its local source\n", 5000);
          }
        });
      }
    });

    cppTest("C29 readback retires copies accepted before a submission throws", (t) => {
      const state = readSycl("c29/state.inc");
      const { fixture, source, executable } = transferFixture(
        t, "mom-c29-readback-", { file: "c29-buffer-readback.cpp", copy: "readback.cpp" });
      const readback = extractCppBlock(state, "static void c29_read_buffer(");
      const guard = '  MomSyclHostTransferGuard host_transfers(queue, "c29 buffer readback");';
      assert.ok(readback.includes(guard));
      for (const fixed of [ false, true ]) {
        writeFiles(fixture, { "readback.inc": fixed ? readback : readback.replace(guard, "") });
        compileCpp(executable, [ ...cpp17.O1, source ]);
        checkControl(executable, [], !fixed, "PASS actual-source C29 accepted readback lifetime\n",
          /C29 accepted readback outlived its caller/, 5000);
      }
    });

    cppTest("C29 cleanup joins owned host searches past their result publication", (t) => {
      const state = readSycl("c29/state.inc"), search = readSycl("c29/search.inc");
      const destructor = extractCppBlock(state, "  ~C29State()");
      const { fixture, source, executable } = cppFixture(
        t, "mom-c29-lifetime-", "c29-search-lifetime.cpp", "probe", "lifetime.cpp");
      fs.copyFileSync(path.join(syclRoot, "c29/cycle.h"), path.join(fixture, "cycle.inc"));
      const local = search.match(/^\s*C29SearchCompletionGuard active_completion_guard[^\n]+/m);
      assert.ok(local);
      writeFiles(fixture, {
        "result-state.inc": extractCppBlock(state, "struct C29QueuedSolution {") + ";\n" +
          extractCppBlock(state, "struct C29ResultState {") + ";\n",
        "guard.inc": extractCppBlock(state, "struct C29SearchCompletionGuard {") + ";\n",
        "local-guard.inc": local[0] + "\n",
        // Run the actual destructor body after the fixture marks cleanup as started.
        "drain.inc": destructor.slice(destructor.indexOf("{") + 1, destructor.lastIndexOf("}")),
      });
      runCpp(executable, [ ...cpp17.O1, "-pthread", "-fsanitize=address", "-fno-omit-frame-pointer", ...noPie, source ],
        { timeout: 5000, stdout: "PASS actual-source C29 search lifetime\n" });
    });

    cppTest("FishHash cooperative selection checks output before timing or caching", (t) => {
      const state = readSycl("fishhash/state.inc"), library = readSycl("lib-internal.h");
      const fixture = plainTempDir(t, "mom-fishhash-cooperative-");
      writeFiles(fixture, {
        "selection.inc": extractBlocks(library, [
          "inline bool mom_parse_env_ulong(", "inline bool mom_parse_env_u32(",
          "inline std::optional<bool> mom_env_flag(", "inline unsigned sycl_default_workgroup(",
          "inline unsigned sycl_env_workgroup(",
        ], "\n") + "\n" + extractBlocks(state, [
          "  static unsigned cooperative_workgroup(", "template <class Search>\nstatic bool selectCooperative(",
        ], "\n"),
      });
      runCpp(path.join(fixture, "fishhash-cooperative"),
        [ ...cpp17.O2, "-I", fixture, native("fishhash-cooperative.cpp") ],
        { env: { ...process.env, MOM_FISHHASH_COOP: undefined }, timeout: 5000,
          stdout: "PASS FishHash cooperative selection\n" });
    });

    function* transferFaults(operations, errors = exceptionNames) {
      for (const [ offset, operation ] of operations.entries()) {
        for (const [ kind, error ] of errors.entries()) {
          for (const secondary of [ 0, 1 ]) {
            const name = (operation ? operation + ": " : "") + error + (secondary ? " and cleanup fault" : "");
            yield { stage: offset + 1, kind, secondary, name };
          }
        }
      }
    }

    // Stage zero checks the success trace in both builds. Only injected faults expose a negative control.
    function transferGroups(t, executable, label, { success, failure, allowNestedAsan }) {
      return (heading, cases) => runGroup(t, heading, cases, (parent, { name, stage, kind = 0, secondary = 0, mode }) =>
        parent.test(label + ": " + name, () => {
          const args = [ stage, kind, secondary ];
          if (mode !== undefined) { args.push(mode); }
          checkTransfer(executable, args, success, stage ? failure : undefined, allowNestedAsan);
        }));
    }

    function checkTransfer(executable, args, success, failure, allowNestedAsan = false) {
      const result = spawnSync(executable, args.map(String), { encoding: "utf8", timeout: FIXTURE_RUN_TIMEOUT });
      assert.equal(result.error, undefined);
      if (failure && allowNestedAsan && (result.signal || /AddressSanitizer/.test(result.stderr))) {
        assert.match(result.stderr, /AddressSanitizer: heap-use-after-free/);
        return;
      }
      assert.equal(result.signal, null);
      if (failure) {
        assert.equal(result.status, 1, result.stdout + result.stderr);
        assert.equal(result.stderr, failure);
      } else {
        assert.equal(result.status, 0, result.stderr);
        assert.equal(result.stdout, success);
      }
    }

    const successTrace = mode => ({ stage: 0, mode, name: [ "device", "shared", "portable" ][mode] + " success wait trace" });

    cppTest("Host upload guards retire accepted copies before caller-owned buffers", async (t) => {
      const { fixture, buildAsan } = transferFixture(t, "mom-host-transfer-fault-", { upload: true });
      const routes = [
        { name: "cn/gpu", file: "cn-gpu/cn-gpu.cpp", end: "  // Initial Keccak", uploads: 1 },
        { name: "Etchash", file: "etchash/etchash.cpp", end: "  sycl::queue& q = state.queue;", uploads: 2 },
        { name: "KawPow", file: "kawpow/kawpow.cpp", end: "  sycl::queue& q = state.queue;", uploads: 1 },
        { name: "FishHash", file: "fishhash/fishhash.cpp", end: "  const auto search", uploads: 2, fixedDag: true },
        { name: "Cooperative KarlsenHashV2", file: "fishhash/fishhash.cpp", end: "  const auto search",
          uploads: 1, fixedDag: true, karlsen: true },
        { name: "Nexa monolithic", file: "nexapow/nexapow.cpp", scope: "  state.init_portable();",
          end: "  state.queue.memset(state.result,", uploads: 3, focused: true },
      ];
      for (const route of routes) {
        await t.test(route.name, async (routeTest) => {
          const entry = readSycl(route.file);
          const scope = route.scope ? entry.slice(entry.indexOf(route.scope)) : entry;
          if (route.scope) { assert.ok(entry.includes(route.scope), route.scope); }
          const upload = extractBetween(scope, "  MomSyclHostTransferGuard ", route.end);
          const setup = route.fixedDag ? `constexpr bool Karlsen = ${Boolean(route.karlsen)}, reuse_target = false;\n` : "";
          writeFiles(fixture, {
            "upload.after.inc": setup + upload,
            // The negative removes only the fix from the otherwise identical real upload scope.
            "upload.before.inc": setup + upload.replace(/^\s*MomSyclHostTransferGuard[^;]*;\n/, ""),
          });
          const cases = [];
          if (route.focused || (route.fixedDag && route.uploads > 1)) {
            for (const [ kind, error ] of exceptionNames.entries()) {
              cases.push({ stage: 4, kind, secondary: kind ? 1 : 0, mode: 0,
                name: "second upload: " + error + (kind ? " and cleanup fault" : "") });
            }
          }
          if (route.focused) {
            cases.push({ stage: 1, secondary: 1, mode: 0, name: "first submit and cleanup fault" });
          } else {
            for (const fault of transferFaults([ "first submit", "later submit", "device query" ])) {
              cases.push({ ...fault, mode: 0 });
            }
          }
          const traces = [ successTrace(0) ];
          if (!route.focused) { traces.push(successTrace(1)); }
          if (route.name === "cn/gpu") { traces.push(successTrace(2)); }
          for (const [ guarded, heading ] of [ "Baseline", "Fixed" ].entries()) {
            const executable = buildAsan("host_transfer_fault_" + guarded, [
              "-DMOM_HOST_TRANSFER_WITH_GUARD=" + guarded, "-DMOM_HOST_TRANSFER_UPLOADS=" + route.uploads ]);
            const group = transferGroups(routeTest, executable, heading.toLowerCase(), {
              success: "PASS actual-source host-transfer lifetime\n",
              failure: guarded ? undefined : "FAIL accepted transfer outlived its host owner\n",
            });
            await group(heading + " upload submission and device query faults", cases);
            await group(heading + " success wait traces", traces);
          }
        });
      }
    });

    cppTest("Changed HooHash and WalaHash matrices invalidate readiness before fallible preparation", async (t) => {
      const { fixture, buildAsan } = transferFixture(t, "mom-matrix-readiness-fault-");
      const cases = [
        { name: "success, old-header change and cache hit", stage: 0 },
        ...transferFaults([ "preparation", "copy submission", "copy completion" ]),
      ];
      for (const [ hoo, name ] of [ "walahash", "hoohash" ].entries()) {
        await t.test(name, async (matrixTest) => {
          const host = expandedSycl(name, name + ".cpp");
          const matrix = hoo
            ? extractBetween(host, "  std::unique_ptr<uint32_t[]> scaled;", "  state.queue.memcpy(state.target")
            : extractBetween(host, "  MomSyclHostTransferGuard ", "\n") + "\n" +
            extractBetween(host, "  if (!state.matrix_ready || std::memcmp(state.matrix_seed, input, 32)) {",
              "  state.queue.memset(state.result");
          const flags = [ "-DMOM_MATRIX_FIXTURE=1", "-DMOM_MATRIX_HOO=" + hoo ];
          for (const fixed of [ 0, 1 ]) {
            writeFiles(fixture, { "matrix.inc": fixed ? matrix : matrix.replace("    state.matrix_ready = false;\n", "") });
            const executable = buildAsan("matrix_fault_" + fixed, flags);
            const group = transferGroups(matrixTest, executable, fixed ? "fixed" : "baseline", {
              success: "PASS actual-source matrix readiness and retry\n",
              failure: fixed ? undefined : "FAIL failed changed header kept the previous matrix ready\n",
            });
            await group(fixed ? "Fixed readiness invalidation" : "Baseline stale readiness", cases);
          }
        });
      }
    });

    function zhashReadback() {
      const session = readSycl("zhash/session.h");
      const fallback = "      FastReadback fallback_fast_readback{};";
      const fast = extractBetween(session, fallback, "      if (options_.collect_stage_times)\n        for (");
      const unpack = extractCppBlock(session, "  struct FastReadback {") + ";\n" +
        extractCppBlock(session, "  static void unpack_counts(");
      const caught = extractBetween(session, "    } catch (const sycl::exception& error) {", "\nprivate:");
      return { session, fallback, fast, unpack, caught };
    }

    cppTest("ZHash nested readbacks retire before catches convert device errors", async (t) => {
      const { session, fast, unpack, caught } = zhashReadback();
      const tailReadback = extractBetween(session, "        std::vector<std::uint32_t> leaves(",
        "        recover_roots(report, leaves.data(), valid.data());");
      const routes = [
        { name: "fast", tail: false, guard: "fast_readback_guard", copies: 2, failCopy: 2, body: fast },
        { name: "tail", tail: true, guard: "tail_readback", copies: 4, failCopy: 4, body: fast + tailReadback },
      ];
      const cases = [{ name: "success wait trace", stage: 0 },
        ...transferFaults([ "" ], [ "std::exception conversion", "std::string", "unknown" ]) ];
      const { fixture, buildAsan } = transferFixture(t, "mom-nested-readback-fault-");
      writeFiles(fixture, {
        "nested-fast-readback.inc": unpack,
        "converted-catch.inc": caught,
        "error-report.inc": extractBetween(session, "  RunReport& device_error_report(", "  void recover_roots("),
      });
      for (const route of routes) {
        await t.test(route.name, async (readbackTest) => {
          const flags = [ "-DMOM_NESTED_FIXTURE=1", "-DMOM_NESTED_FAIL_COPY=" + route.failCopy,
            "-DMOM_NESTED_COPIES=" + route.copies, "-DMOM_NESTED_TAIL=" + Number(route.tail) ];
          for (const fixed of [ 0, 1 ]) {
            writeFiles(fixture, {
              "nested.inc": fixed ? route.body :
                route.body.replace(new RegExp(`^\\s*MomSyclHostTransferGuard ${route.guard}[^\\n]+\\n`, "m"), ""),
            });
            const executable = buildAsan("nested_fault_" + fixed, flags);
            const group = transferGroups(readbackTest, executable, fixed ? "fixed" : "baseline", {
              success: "PASS actual-source nested readback and converted status\n", allowNestedAsan: true,
              failure: fixed ? undefined : "FAIL nested readback left its try-local destination pending\n",
            });
            await group((fixed ? "Fixed" : "Baseline") + " nested readback lifetime", cases);
          }
        });
      }
    });

    cppTest("ZHash host-USM session buffers zero, fall back independently, and retire exactly once", (t) => {
      const { session, fast, unpack, caught, fallback: fallbackReadback } = zhashReadback();
      const { fixture, library, buildAsan } = transferFixture(t, "mom-zhash-host-usm-");
      const fallback = "      alignas(std::uint64_t) std::uint8_t fallback_input[input_storage_bytes];";
      const inputSource = extractBetween(session, fallback, "      std::array<sycl::event, 6> stages;", { inclusiveEnd: true });
      const input = inputSource.replace(fallback, `${fallback}\n      std::memset(fallback_input, 0xa5, sizeof(fallback_input));`);
      assert.notEqual(input, inputSource, "seed stack fallback with nonzero bytes before the actual production clear");
      const readback = fast.replace(fallbackReadback,
        `${fallbackReadback}\n      std::memset(&fallback_fast_readback, 0xa5, sizeof(fallback_fast_readback));`);
      assert.notEqual(readback, fast, "poison stack readback before the actual full-packet copy");
      writeFiles(fixture, {
        "zhash-fast-readback.inc": unpack,
        "usm.inc": extractCppBlock(library, "class UsmPtr {") + ";\n" +
          extractCppBlock(library, "UsmPtr<T> mom_usm_host("),
        "zhash-host-fields.inc": extractBetween(session, "  UsmPtr<FastReadback> fast_readback_;", "\n#ifdef MOM_SYCL_ADAPTIVECPP_CUDA"),
        "zhash-host-alloc.inc": extractBetween(session, "    if (device.has(sycl::aspect::usm_host_allocations)) {",
          "    input_storage_ = allocate_objects"),
        "zhash-destructor.inc": extractCppBlock(session, "  ~Session() {").replace("~Session()", "~ZHashUsmSession()"),
        "zhash-input.inc": input,
        "zhash-readback.inc": readback,
        "zhash-catch.inc": caught,
        "zhash-error-report.inc": extractBlocks(session, [ "  RunReport& device_error_report(", "  static void pack_input(" ]),
      });
      const compile = name => buildAsan(name, [ "-DMOM_ZHASH_USM_FIXTURE=1" ], 30000);
      const fixed = compile("zhash_host_usm_fixed");
      for (const mode of [ "buffers", "fallback-readback", "fallback-input", "fallback-both",
        "partial-free", "input-fault", "readback-fault" ]) {
        expectRun(fixed, [ mode ], {
          timeout: 5000, stdout: "PASS actual-source ZHash host-USM lifetime, fallback and retirement\n",
        });
      }
      const inputGuard = "      MomSyclHostTransferGuard input_transfer(queue_, \"zhash input upload\");";
      assert.ok(input.includes(inputGuard), "input fault case must exercise the actual input guard");
      writeFiles(fixture, { "zhash-input.inc": input.replace(inputGuard + "\n", "") });
      const inputFailure = spawnSync(compile("zhash_host_usm_no_input_guard"), [ "input-fault" ], { encoding: "utf8", timeout: 5000 });
      assert.equal(inputFailure.error, undefined);
      assert.notEqual(inputFailure.status, 0, "the removed input guard must fail");
      assert.match(inputFailure.stderr, /AddressSanitizer: stack-use-after-return/);

      const readbackGuard = "      MomSyclHostTransferGuard fast_readback_guard(queue_, \"zhash fast readback\");";
      assert.ok(readback.includes(readbackGuard), "readback fault case must exercise the actual readback guard");
      writeFiles(fixture, { "zhash-input.inc": input, "zhash-readback.inc": readback.replace(readbackGuard + "\n", "") });
      expectRun(compile("zhash_host_usm_no_readback_guard"), [ "readback-fault" ], {
        timeout: 5000, status: 1, stderr: "FAIL readback guard did not retire the fallback packet before unwinding\n",
      });
    });

    cppTest("Nexa staged and Octopus entry faults retire uploads and invalidate retry caches", async (t) => {
      const octopus = expandedSycl("octopus/octopus.cpp");
      const nexa = readSycl("nexapow/sycl-pipeline.inc");
      const catchStart = octopus.lastIndexOf("  } catch (...) {");
      const catchEnd = octopus.lastIndexOf("\n}");
      assert.ok(catchStart > 0 && catchEnd > catchStart);
      const caught = octopus.slice(catchStart, catchEnd);
      const routes = [
        { name: "Nexa staged", octopus: 0, entry: extractBetween(nexa,
          "    MomSyclHostTransferGuard host_transfers(queue, \"nexapow staged host transfers\");",
          "    U256* private_keys = private_keys_;") },
        { name: "Octopus", octopus: 1, entry: extractBetween(octopus,
          "  const bool header_changed = state.ensure_points(input);", "    const FastModData cache_mod =") },
      ];
      const { fixture, buildAsan } = transferFixture(t, "mom-entry-transfer-fault-");
      writeFiles(fixture, {
        "search-result.inc": extractBetween(nexa, "struct SearchResult {", "struct HeaderContext {"),
        "points-cache-hit.inc": extractBetween(octopus, "    if (points_ready && std::memcmp(points_header.data()", "    const uint64_t v0 ="),
        "points-cache-commit.inc": extractBetween(octopus, "    std::memcpy(points_header.data(), next_header, HASH_LEN);",
          "    points_version ="),
      });
      for (const route of routes) {
        await t.test(route.name, async (entryTest) => {
          const variants = [{ name: "baseline lifetime", guard: 0, ready: 1,
            failure: "FAIL accepted entry transfer outlived its host owner\n" }];
          if (route.octopus) {
            variants.push({ name: "baseline readiness", guard: 1, ready: 0,
              failure: "FAIL Octopus fault kept header or target cache ready\n" });
          }
          variants.push({ name: "fixed", guard: 1, ready: 1 });
          const flags = [ "-DMOM_ENTRY_FIXTURE=1", "-DMOM_ENTRY_OCTOPUS=" + route.octopus,
            "-DMOM_SYCL_PORTABLE_OPENCL=1" ];
          for (const variant of variants) {
            writeFiles(fixture, {
              "entry.inc": variant.guard ? route.entry : route.entry.replace(/^\s*MomSyclHostTransferGuard[^\n]+\n/m, ""),
              "entry-catch.inc": variant.ready ? caught : caught.replace("    state.points_ready = state.target_ready = false;\n", ""),
            });
            const executable = buildAsan(`entry_fault_${route.octopus}_${variant.name}`, flags);
            await entryTest.test(variant.name, { concurrency: false }, async (variantTest) => {
              const group = transferGroups(variantTest, executable, variant.name, {
                success: "PASS actual-source entry transfers and cache readiness\n", failure: variant.failure,
              });
              const traces = route.octopus ? [ successTrace(0), successTrace(1) ] : [ successTrace(0) ];
              await group(variant.name + ": success wait traces", traces);
              const operations = route.octopus
                ? [ "first submit", "later submit", "device query", "second upload" ]
                : [ "result memset submit", "later submit", "device query" ];
              for (const [ stage, faults ] of Map.groupBy(transferFaults(operations), fault => fault.stage)) {
                const cases = [];
                for (const fault of faults) {
                  cases.push({ ...fault, mode: 0, name: "device " + fault.name });
                  if (route.octopus && variant.guard && stage !== 4) {
                    cases.push({ ...fault, mode: 1, name: "shared " + fault.name });
                  }
                }
                await group(variant.name + ": " + operations[stage - 1], cases);
              }
            });
          }
        });
      }
    });
  });
});
