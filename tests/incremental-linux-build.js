"use strict";

const { test, assert, fs, path, assertMatches, expectRun, fixtureTest, fixtureTests, mkdir, readJson, sha256,
  tempDir, testValue, writeFile, writeFiles, assertIncludes, assertRows, writeJson, testRows, repo, assertFields,
  plainTempDir, testCases, spawnSync: spawnSync_1, assertProperties } = require("./common/host-test");
const vm = require("node:vm");
const { execFileSync, spawnSync } = require("node:child_process");
const { archiveSha256, toolsComponents, metadataInstallTargets, installTargets, linuxLlvmSdkPlan,
  verifySourceVersion, llvmSourceSnapshot, verifyArchiveCatalog, llvmStaticTargets, linuxDistributionSelection,
  verifyDistributionGraph, cmakeCache, auditLinuxLlvmPrefix, phaseBuildArgs, findClangLinkCommand,
  verifyAmdgpulibCallsCompileFlag } = require("../scripts/build-native-llvm-sdk");
const { sourceDirectories, archiveName, llvmAmdgpulibCallsCompileOptionsShim,
  verifyCmakeVersion } = require("../scripts/native-llvm-sdk");
const { exportRocmHipHeaders, rocmHipHeaderInputs } = require("../scripts/native-rocm-hip-headers");
const nativeCi = require("../scripts/native-ci-job");
const { gitSourceComponents } = require("../scripts/fetch-native-sdk-sources");
const { sdkSourceFiles } = require("../scripts/prepare-native-sdk-sources");
const { validateConfig, hiprtcHeaders, resourcePlan,
  buildResources } = require("../scripts/build-native-rocm-resources");

const scripts = path.resolve(__dirname, "../scripts"), helper = path.join(scripts, "linux-build-state.js");
const receiptFile = "build/.mom-content-state.json";
const fileDigest = file => sha256(fs.readFileSync(file));

// Real state and CPU probes, inert compiler wrappers and a private two-object Makefile.
function fixture(t, environment) {
  const root = tempDir(t, "mom-linux-incremental-test-");
  const at = (...parts) => path.join(root, ...parts);
  const put = (name, text, mode) => writeFile(at(name), text, mode);
  const putBackdated = (name, text, time = new Date(0)) => {
    const file = put(name, text);
    fs.utimesSync(file, time, time);
  };
  for (const dir of [ "sycl", "xmrig" ]) { fs.mkdirSync(at(dir)); }
  const scriptsDir = mkdir(at("scripts"));
  for (const name of [ "linux-build-state.js", "build-source-inputs.js", "build-helpers.sh", "build-environment.js",
    "cpu-cflags.sh", "cpu-optflags.sh", "cpu-feature.sh" ]) {
    fs.copyFileSync(path.join(scripts, name), path.join(scriptsDir, name));
  }
  // It reads recipe scripts with acorn, as a real checkout after npm ci.
  fs.cpSync(path.dirname(require.resolve("acorn/package.json")), at("node_modules/acorn"), { recursive: true });
  writeFiles(scriptsDir, [ "cxx-combined.sh", "cxx-adaptivecpp.sh", "cxx-oneapi.sh", "combined-build.sh",
    "adaptivecpp-entrypoint.sh", "multicompiler-entrypoint.sh" ], "#!/bin/sh\nexit 0\n");
  put("binding.gyp", "{}");
  put("runtime/system-driver.h", "#pragma once\n");
  put("native/a.h", "#define A 1\n");
  put("native/a.c", '#include "a.h"\nint a(void) { return A; }\n');
  put("native/b.c", "int b(void) { return 2; }\n");
  // Source-only tests do not require global node-gyp. This strict identity probe cannot configure
  // or build; native qualification exercises the actual installed command separately.
  put("fixture-gyp/bin/node-gyp",
    '#!/bin/sh\n[ "$#" -eq 1 ] && [ "$1" = --version ] || exit 2\nprintf "v12.2.0\\n"\n', 0o755);
  put("fixture-gyp/package.json", '{"name":"node-gyp","version":"12.2.0"}');
  put("fixture-gyp/addon.gypi", "{}");
  const env = { ...process.env, MOM_FORCE_REBUILD: "0", CFLAGS: "", CXXFLAGS: "", CPPFLAGS: "",
    PATH: at("fixture-gyp/bin") + path.delimiter + (process.env["PATH"] || "") };
  const dependencyArgument = execFileSync("bash", [ "-ec", 'source scripts/build-helpers.sh; printf "%s" "$mom_make_dependency_args"' ],
    { cwd: root, env, encoding: "utf8" });
  Object.assign(env, environment);
  const state = (operation, compiler = "cc") => execFileSync(process.execPath,
    [ "scripts/linux-build-state.js", operation, "build", "fixture", compiler ],
    { cwd: root, env, encoding: "utf8", stdio: "pipe" }).trim();
  const configure = () => put("build/Makefile", `DEPFLAGS = -MMD -MF $(depfile).raw
depfile = Release/.deps/$@.d
OBJECTS := $(patsubst ../native/%.c,Release/obj.target/mom/native/%.o,$(wildcard ../native/*.c))
all: Release/mom.node
Release/mom.node: $(OBJECTS)
\tcc -shared $^ -o $@
\t@echo link >> ../events
Release/obj.target/mom/native/%.o: ../native/%.c
\t@mkdir -p $(dir $@) Release/.deps/$(dir $@)
\tcc -fPIC $(DEPFLAGS) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
\tmv $(depfile).raw $(depfile)
\t@echo $* >> ../events
-include Release/.deps/Release/obj.target/mom/native/*.o.d
`);
  const build = (afterCompile) => {
    const mode = state("prepare");
    if (!fs.existsSync(at("build/Makefile"))) { configure(); }
    execFileSync("make", [ "-s", "-C", "build", dependencyArgument ], { cwd: root, env, stdio: "pipe" });
    afterCompile?.();
    state("finish");
    return mode;
  };
  const events = () => fs.readFileSync(at("events"), "utf8").trim().split("\n");
  const receipt = () => readJson(at(receiptFile));
  function expectBuild(mode, expectedEvents) {
    const result = build();
    if (mode) { assert.equal(result, mode); }
    if (expectedEvents) { assert.deepEqual(events(), expectedEvents); }
  }
  const expectPaths = (present, names) => {
    for (const name of names) { assert.equal(fs.existsSync(at(name)), present, name); }
  };
  return { root, at, put, putBackdated, env, state, build, events, receipt, expectBuild, expectPaths };
}

function builtFixture(t, environment) {
  const f = fixture(t, environment);
  f.build();
  return f;
}

function assertCleanThenIncremental(f, changes) {
  Object.assign(f.env, changes);
  f.expectBuild("clean");
  f.expectBuild("incremental");
}

test.describe("Linux completed CPU portability profiles", { skip: process.platform !== "linux" }, () => {
  const portableEnv = { MOM_PORTABLE_BUILD: "1", MOM_CPU_MARCH: "" };
  for (const [ portable, march, expected ] of [[ "1", "", true ], [ "0", "", false ], [ "0", "native", false ],
    [ "1", "native", true ], [ undefined, "", false ]]) {
    test("completed profile records both controls: " + JSON.stringify([ portable, march ]), t => {
      const f = builtFixture(t, { MOM_PORTABLE_BUILD: portable, MOM_CPU_MARCH: march });
      assert.deepEqual(f.receipt().portability, { portable: expected, cpuMarch: march });
    });
  }
  for (const name of [ "MOM_PORTABLE_BUILD", "MOM_CPU_MARCH" ]) {
    test("changing " + name + " during compilation cannot produce a completed profile", t => {
      const f = fixture(t, portableEnv);
      assert.throws(() => f.build(() => { f.env[name] = name === "MOM_CPU_MARCH" ? "native" : "0"; }), /toolchain changed/);
      assert.equal(fs.existsSync(f.at(receiptFile)), false);
    });
  }
  for (const altered of [ undefined, { portable: false, cpuMarch: "native" }]) {
    test("missing or contradictory old profiles require rebuilding, not restamping: " + JSON.stringify(altered), t => {
      const f = builtFixture(t, portableEnv);
      const previous = f.receipt(); previous.portability = altered;
      f.put(receiptFile, JSON.stringify(previous));
      f.expectBuild("clean", [ "a", "b", "link", "a", "b", "link" ]);
      assert.deepEqual(f.receipt().portability, { portable: true, cpuMarch: "" });
    });
  }
  test("an unchanged portable generation preserves Engineering incremental reuse", t => {
    const f = builtFixture(t, portableEnv);
    const events = f.events(); f.put("controller.js", "changed JS only");
    f.expectBuild("incremental", events);
    assert.deepEqual(f.receipt().portability, { portable: true, cpuMarch: "" });
  });
});

fixtureTest("quiet build commands preserve failure status and diagnostics", fixture, { skip: process.platform !== "linux" }, (f) => {
  const run = command => expectRun("bash", [ "-ec", "source scripts/build-helpers.sh; " + command ],
    { cwd: f.root, env: { ...f.env, MOM_BUILD_LOG: f.at("build/build.log") }, status: 37 });
  const result = run('mom_run_quiet "fixture command" sh -c \'printf "command details\\n" >&2; exit 37\'');
  assertMatches(result.stderr, [ /fixture command failed/, /command details/ ]);

  run('cat() { return 1; }; mom_run_quiet "fixture command" sh -c "exit 37"');
});

fixtureTest("Linux worker builds reject malformed job counts before the build starts", fixture, { skip: process.platform !== "linux" }, (f) => {
  expectRun("bash", [ "-ec",
    "source scripts/build-helpers.sh; nproc() { echo 7; }; unset MOM_BUILD_JOBS; mom_build_jobs; MOM_BUILD_JOBS=3 mom_build_jobs" ],
  { cwd: f.root, env: f.env, stdout: "7\n3\n" });
  for (const script of [ "adaptivecpp-entrypoint", "combined-build", "multicompiler-entrypoint" ]) {
    for (const value of [ "", "0", "-2", " 2", "two" ]) {
      expectRun("bash", [ `scripts/${script}.sh` ], {
        cwd: path.resolve(__dirname, ".."), env: { ...f.env, MOM_BUILD_JOBS: value },
        status: 2, stderr: /MOM_BUILD_JOBS must be a positive decimal integer/,
      });
    }
  }
});

test.describe("Linux content-based incremental build", { skip: process.platform !== "linux" }, () => {
  const entry = fs.readFileSync(path.join(scripts, "multicompiler-entrypoint.sh"), "utf8");
  const initial = [ "a", "b", "link" ], rebuiltA = [ ...initial, "a", "link" ];
  const objects = "Release/obj.target/mom/native/", deps = "build/Release/.deps/" + objects;
  const aObject = objects + "a.o", bObject = objects + "b.o", aDeps = deps + "a.o.d";
  const buildTest = fixtureTests({}, fixture);
  const rebuiltTest = fixtureTests({}, builtFixture);
  const cudaTest = fixtureTests({}, t => fixture(t, { MOM_COMBINED_TARGETS: "nvidia_gpu_sm_80" }));

  buildTest("Engineering JavaScript edits execute directly without recompiling or relinking native objects", f => {
    const source = fs.readFileSync(path.resolve(__dirname, "../miner/algorithms.js"), "utf8");
    f.put("controller.js", source);
    const run = (argument = '"cuckaroo"') => spawnSync(process.execPath,
      [ "-e", `console.log(require('./controller').normalizeAlgoName(${argument}))` ],
      { cwd: f.root, encoding: "utf8", timeout: 10000 });
    f.build();
    const events = f.events();
    const binary = f.at("build/Release/mom.node");
    const originalDigest = fileDigest(binary);
    const modified = fs.statSync(binary).mtimeMs;
    assert.equal(run().stdout.trim(), "c29");
    const changed = source.replace('"cuckaroo", "c29"', '"cuckaroo", "fixture"');
    assert.notEqual(changed, source);
    f.put("controller.js", changed);
    f.expectBuild("incremental");
    assert.deepEqual(f.events(), events, "JavaScript must not enter the native compile/link graph");
    assert.equal(fs.statSync(binary).mtimeMs, modified);
    assert.equal(fileDigest(binary), originalDigest);
    assert.equal(run().stdout.trim(), "fixture", "Node must observe the edited original source");
    const failure = run("123");
    assert.equal(failure.status, 1);
    assert.match(failure.stderr, /TypeError: Algorithm name must be a string/);
    assert.ok(failure.stderr.includes(f.at("controller.js")), "Keep direct-source stack traces");
  });

  buildTest("Linux compiler boundary consumes npm scaffolding once and preserves caller tool paths", f => {
    f.put("package.json", JSON.stringify({ scripts: { probe: "bash scripts/probe.sh" }}));
    f.put("scripts/probe.sh", [
      "set -eu",
      "source scripts/build-helpers.sh",
      "source scripts/build-helpers.sh",
      'node -e \'console.log("FIXTURE_PATH=" + JSON.stringify({path:process.env.PATH,anchor:!!process.env.npm_package_json}))\'',
    ].join("\n"));
    const npmCli = process.env["npm_execpath"];
    const command = npmCli ? process.execPath : "npm";
    const args = [ ...(npmCli ? [ npmCli ] : []), "run", "probe" ];
    const env = { ...process.env, npm_package_json: "", npm_config_update_notifier: "false" };
    for (const callerPath of [ env["PATH"] || "",
      f.at("node_modules/.bin") + path.delimiter + (env["PATH"] || "") ]) {
      for (let invocation = 0; invocation < 2; invocation++) {
        const result = expectRun(command, args, { cwd: f.root, env: { ...env, PATH: callerPath }, timeout: 20000 });
        const marker = result.stdout.split(/\r?\n/).find(line => line.startsWith("FIXTURE_PATH="));
        assert.ok(marker);
        assert.deepEqual(JSON.parse(marker.slice("FIXTURE_PATH=".length)), { path: callerPath, anchor: false });
      }
    }
  });

  buildTest("optional SDK include aliases bind missing, retargeted and repaired states without masking other errors", f => {
    // Exercise the exact shared production function; native preflight covers /opt SDK inventory
    // admission, without making source-only fixtures require privileged writes under /opt.
    const source = fs.readFileSync(helper, "utf8").match(/^function optionalSdkMetadata[^]*?\n}/m)?.[0];
    assert.ok(source);
    const metadata =
      vm.runInNewContext("(" + source + ")", { fs, Error });
    fs.mkdirSync(f.at("sdk/include"), { recursive: true });
    const alias = f.at("sdk/include/llvm");
    fs.symlinkSync("llvm-one", alias);
    const missing = metadata(alias);
    assert.equal(missing?.[0], "symlink");
    assert.equal(missing?.[3], "missing");
    fs.unlinkSync(alias);
    fs.symlinkSync("llvm-two", alias);
    const retargeted = metadata(alias);
    assert.notEqual(JSON.stringify(retargeted), JSON.stringify(missing));
    f.put("sdk/include/llvm-two/header.h", "repaired");
    assert.notEqual(JSON.stringify(metadata(alias)), JSON.stringify(retargeted));
    assert.equal(metadata(alias)?.length, 3);
    assert.equal(metadata(alias, true), null);
    fs.unlinkSync(alias);
    fs.symlinkSync("llvm", alias);
    assert.throws(() => metadata(alias), { code: "ELOOP" });
    assert.throws(() => metadata(f.at("absent")), { code: "ENOENT" });
  });

  buildTest("SYCL compile wrapper merges complete per-target graphs and refuses missing or malformed leaves", f => {
    f.put("fake-compiler", `#!/usr/bin/env bash
set -euo pipefail
host= previous= target=
for arg in "$@"; do
  if [ "$previous" = -MF ]; then host=$arg; fi
  case "$arg" in
    -Xsycl-target-frontend=*) target=\${arg#*=} ;;
    -MF?*)
      if [ "\${PROBE_MISSING:-}" = "$target" ]; then continue; fi
      if [ "\${PROBE_MALFORMED:-}" = "$target" ]; then printf 'invalid\\n' >"\${arg#-MF}";
      else printf 'result.o: ../sycl/source.cpp ../sycl/%s.inc\\n' "$target" >"\${arg#-MF}"; fi ;;
  esac
  previous=$arg
done
printf 'result.o: ../sycl/source.cpp ../native/host.h\\n' >"$host"
printf 'compile\\n' >> events
`, 0o755);
    const compile = (extra = {}) => execFileSync("bash", [ "-ec",
      "source scripts/build-helpers.sh; mom_compile_sycl_dependencies spir64,nvidia_gpu_sm_80 scripts/linux-build-state.js ./fake-compiler -MD -MF raw.d -c source.cpp" ],
    { cwd: f.root, env: { ...f.env, ...extra }, stdio: "pipe" });
    compile();
    const merged = fs.readFileSync(f.at("raw.d"), "utf8");
    assertMatches(merged, [ /host\.h/, /spir64\.inc/, /nvptx64-nvidia-cuda\.inc/ ]);
    assert.equal(merged.split("\n").filter(Boolean).length, 1);
    assert.deepEqual(f.events(), [ "compile" ]);
    assert.throws(() => compile({ PROBE_MISSING: "spir64" }));
    assert.throws(() => compile({ PROBE_MALFORMED: "nvptx64-nvidia-cuda" }));
    f.put("outside", "keep");
    fs.unlinkSync(f.at("raw.d"));
    fs.symlinkSync(f.at("outside"), f.at("raw.d"));
    assert.throws(() => compile());
    assert.equal(fs.readFileSync(f.at("outside"), "utf8"), "keep");
  });

  buildTest("merged device-only graph invalidates a backdated include without rebuilding unrelated objects", f => {
    f.put("sycl/device.inc", "device one\n");
    f.build(() => {
      f.put("device.d", "Release/obj.target/mom/native/a.o: ../sycl/device.inc\n");
      execFileSync(process.execPath, [ helper, "merge-deps", aDeps, "device.d" ], { cwd: f.root });
    });
    const header = f.at("sycl/device.inc");
    const stat = fs.statSync(header);
    f.put("sycl/device.inc", "device two\n");
    fs.utimesSync(header, stat.atime, stat.mtime);
    assert.equal(f.state("prepare"), "incremental");
    f.expectPaths(false, [ "build/" + aObject ]);
    f.expectPaths(true, [ "build/" + bObject ]);
  });

  buildTest("cache parent and fixed worker symlinks are refused before parking or deleting outputs", f => {
    f.put("build/keep.txt", "keep");
    f.put("outside/keep.txt", "keep");
    const admit = () => execFileSync("bash", [ "-ec",
      "source scripts/build-helpers.sh; mom_assert_linux_cache_paths build/cache; mv build build-platforms-hold" ],
    { cwd: f.root, stdio: "pipe" });
    const cache = f.at("build/cache");
    fs.symlinkSync(f.at("outside"), cache);
    assert.throws(admit);
    fs.unlinkSync(cache);
    fs.mkdirSync(cache);
    for (const key of [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]) {
      const worker = path.join(cache, key);
      fs.symlinkSync(f.at("outside"), worker);
      assert.throws(admit);
      fs.unlinkSync(worker);
    }
    assert.equal(fs.existsSync(f.at("build-platforms-hold")), false);
    assert.equal(fs.readFileSync(f.at("outside/keep.txt"), "utf8"), "keep");
    assert.equal(fs.readFileSync(f.at("build/keep.txt"), "utf8"), "keep");
    fs.symlinkSync(f.at("outside"), path.join(cache, "custom"));
    admit();
    assert.equal(fs.lstatSync(f.at("build-platforms-hold/cache/custom")).isSymbolicLink(), true);
    assert.ok(entry.indexOf("mom_assert_linux_cache_paths build/cache") < entry.indexOf("if [ -d build ]; then mv build"));
    const adaptive = fs.readFileSync(path.join(scripts, "adaptivecpp-entrypoint.sh"), "utf8");
    assert.ok(adaptive.indexOf('mom_assert_linux_cache_paths "$build_root_path/cache"') < adaptive.indexOf("mkdir -m 0700"));
  });

  buildTest("missing oneAPI fails before host cache locking or build-tree mutations", f => {
    const start = entry.indexOf("if [ ! -r /opt/intel/oneapi/setvars.sh ]; then");
    const end = entry.indexOf("\nset +u", start);
    assert.ok(start >= 0 && end > start);
    assert.ok(start < entry.indexOf("lock_dir=$(git rev-parse"));
    assert.ok(start < entry.indexOf("if [ -d build ]; then mv build"));
    f.put("build/keep.txt", "keep");
    // Exercise the production guard and lock branch with an absent fixture SDK, never /opt.
    const admission = entry.slice(start, end).replace("/opt/intel/oneapi/setvars.sh", '"$PWD/missing-setvars.sh"');
    const probe = [
      'unexpected() { printf "%s\\n" "$1" >> unexpected-events; return 77; }',
      ...[ "git", "mkdir", "flock", "mv", "node-gyp" ].map(command => `${command}() { unexpected ${command}; }`),
      admission,
      "mv build build-platforms-hold",
      "node-gyp build",
    ].join("\n");
    expectRun("bash", [ "-euc", probe ], { cwd: f.root, env: { ...f.env, MOM_DEV_HOST: "1" },
      timeout: 10000, status: 2, stderr: /Missing oneAPI development tools.*scripts\/install-dev\.sh/ });
    f.expectPaths(false, [ "unexpected-events", "build-platforms-hold" ]);
    assert.equal(fs.readFileSync(f.at("build/keep.txt"), "utf8"), "keep");
  });

  test("native cache admission rejects nonwritable selected paths before parking but ignores unselected caches", t => {
    const start = entry.indexOf("mom_assert_linux_cache_paths build/cache\n");
    const end = entry.indexOf("\ncache_root=", start);
    assert.ok(start >= 0 && end > start);
    for (const blocked of [ "build", "build/cache", "build/cache/oneapi", "build/cache/dpcpp" ]) {
      const f = fixture(t);
      for (const key of [ "oneapi", "dpcpp" ]) {
        fs.mkdirSync(f.at("build/cache", key), { recursive: true });
      }
      // Mock only the permission predicate: root-running fixtures must also reject unwritable caches.
      const probe = [
        "source scripts/build-helpers.sh",
        "build_compilers=(oneapi); platforms_hold=build-platforms-hold",
        '[() { if [[ $# = 4 && $1 = ! && $2 = -w ]]; then [[ $3 = "$UNWRITABLE" ]]; else builtin [ "$@"; fi; }',
        'mv() { printf "park\\n" > parking-event; }',
        entry.slice(start, end),
      ].join("\n");
      const selected = blocked !== "build/cache/dpcpp";
      const result = expectRun("bash", [ "-euc", probe ], { cwd: f.root,
        env: { ...f.env, MOM_DEV_HOST: "1", UNWRITABLE: blocked }, timeout: 10000, status: selected ? 2 : 0 });
      assert.equal(fs.existsSync(f.at("parking-event")), !selected);
      if (selected) {
        assert.ok(result.stderr.includes(`Native development requires a writable cache: ${blocked}.`));
        assert.match(result.stderr, /Repair its ownership before retrying/);
      }
    }
  });

  testValue("cache ownership return is root-only and precedes platform-tree restoration",
    assert.match, () => entry, /^if \[ "\$EUID" -eq 0 \]; then chown -R --reference="\$PWD" "\$cache_root"; fi\nrestore_platform_tree$/m);

  buildTest("DPC++ and OpenCL reuse their own cached trees and publish profile-specific workers", f => {
    const start = entry.indexOf("\npublish() {"), dispatch = entry.indexOf("\nfor compiler in ", start),
      end = entry.indexOf("\ndone", dispatch);
    assert.ok(start >= 0 && dispatch > start && end > dispatch);
    f.put("scripts/combined-build.sh", [
      "setting() { printenv \"$1\" || printf unset; }",
      'printf "%s:%s:%s:%s\\n" "$(cat build/cache-key)" "$(setting MOM_DPCPP_IMPL)" "$(setting MOM_COMBINED_TARGETS)" "$(setting MOM_INTEL_AOT_DEVICE)" > build/Release/mom.node',
    ].join("\n") + "\n");
    const workers = new Map([[ "dpcpp", "dpcpp:unset:unset:unset\n" ], [ "dpcpp-opencl", "dpcpp-opencl:dpcpp-opencl:spir64:\n" ]]);
    for (const key of workers.keys()) {
      f.put("cache/" + key + "/cache-key", key);
      f.put("cache/" + key + "/Release/mom.node", "stale");
    }
    execFileSync("bash", [ "-euc", [
      "unset MOM_DPCPP_IMPL MOM_COMBINED_TARGETS MOM_INTEL_AOT_DEVICE",
      "cache_root=cache; artifact_dir=artifacts; build_compilers=(dpcpp dpcpp-opencl)",
      'source_fingerprint() { printf "fingerprint-%s\\n" "$1"; }',
      entry.slice(start, end + "\ndone".length),
    ].join("\n") ], { cwd: f.root, env: f.env, timeout: 10000 });
    assert.equal(fs.existsSync(f.at("build")), false);
    for (const [ key, expected ] of workers) {
      const artifact = f.at("artifacts", key, "mom.node");
      assert.equal(fs.readFileSync(artifact, "utf8"), expected);
      assert.equal(fs.readFileSync(f.at("cache", key, "Release", "mom.node"), "utf8"), expected);
      assert.equal(fs.readFileSync(artifact + ".sources.sha256", "utf8"), "fingerprint-" + key + "\n");
    }
  });

  buildTest("content edits with preserved/backdated mtimes invalidate only dependent objects and skip no-op relink", f => {
    f.expectBuild("clean", initial);
    f.expectBuild("incremental", initial);
    const source = f.at("native/a.c");
    const old = new Date("2000-01-01T00:00:00Z");
    f.putBackdated("native/a.c", '#include "a.h"\nint a(void) { return A + 1; }\n', old);
    f.expectBuild(null, rebuiltA);
    assert.equal(fs.statSync(source).mtimeMs, old.getTime());
    f.putBackdated("native/a.h", "#define A 3\n", old);
    f.expectBuild(null, [ ...rebuiltA, "a", "link" ]);
  });

  rebuiltTest("graph, effective flags, compiler content and clean override invalidate all objects", f => {
    f.putBackdated("binding.gyp", '{"changed":true}');
    f.expectBuild("clean");
    f.env["CXXFLAGS"] = "-DFIXTURE_CHANGED";
    f.expectBuild("clean");
    f.env["MOM_FORCE_REBUILD"] = "1";
    f.expectBuild("clean");
    assert.equal(f.events().filter(event => event === "b").length, 4);
  });

  rebuiltTest("new/deleted headers invalidate conservatively and force graph refresh", f => {
    f.put("native/new.h", "#define NEW 1\n");
    f.expectBuild("incremental");
    fs.unlinkSync(f.at("native/new.h"));
    f.expectBuild("incremental");
    assert.equal(f.events().filter(event => event === "b").length, 3);
  });

  rebuiltTest("successful builds prune renamed/deleted-source dependencies and reserved residue, not custom data", f => {
    const current = fs.readFileSync(f.at(deps + "b.o.d"));
    const residue = [ aDeps + ".raw", "build/.deps/Release/obj.target/mom/native/deleted.o.d", "build/.node-version",
      "build/.mom-content-pending.json." + "a".repeat(24) + ".tmp", receiptFile + "." + "b".repeat(24) + ".tmp" ];
    writeFiles(f.root, residue, "interrupted build");
    const custom = [ "build/.mom-content-state.json.short.tmp", "build/custom/notes.o.d",
      "build/Release/.deps/custom.o.d", "build/other-platform/keep.txt", "build/custom-cache/keep.txt" ];
    writeFiles(f.root, custom, "keep");
    fs.renameSync(f.at("native/a.c"), f.at("native/renamed.c"));
    f.build();
    f.expectPaths(false, [ aDeps, ...residue ]);
    assert.ok(fs.existsSync(f.at(deps + "renamed.o.d")));
    assert.deepEqual(fs.readFileSync(f.at(deps + "b.o.d")), current);
    for (const name of custom) { assert.equal(fs.readFileSync(f.at(name), "utf8"), "keep"); }
    fs.unlinkSync(f.at("native/renamed.c"));
    f.build();
    assert.equal(fs.existsSync(f.at(deps + "renamed.o.d")), false);
    assert.ok(fs.existsSync(f.at(deps + "b.o.d")));
  });

  rebuiltTest("successful cleanup bounds abandoned dependency intermediates and empty generated directory chains", f => {
    const deps = "build/Release/.deps/Release/obj.target/";
    const current = deps + "mom/native/b.o.d";
    const content = fs.readFileSync(f.at(current));
    const obsolete = deps + "retired/nested/deleted.o.d";
    const intermediates = [ current + ".raw", current + ".raw.device-spir64",
      obsolete + ".raw.device-nvptx64-nvidia-cuda" ];
    f.put(obsolete, "obsolete dependency");
    for (const name of intermediates) { f.put(name, "interrupted dependency"); }
    fs.mkdirSync(f.at("build/Release/obj.target/retired/nested"), { recursive: true });
    const unrelated = deps + "custom/keep.o.d.raw.device-invalid.target";
    f.put(unrelated, "keep");
    fs.mkdirSync(f.at(deps + "unrelated-empty"));
    f.state("prepare");
    f.expectPaths(true, intermediates);
    f.build();
    f.expectPaths(false, [ obsolete, ...intermediates, deps + "retired", "build/Release/obj.target/retired" ]);
    assert.deepEqual(fs.readFileSync(f.at(current)), content);
    assert.equal(fs.readFileSync(f.at(unrelated), "utf8"), "keep");
    assert.ok(fs.existsSync(f.at(deps + "unrelated-empty")));
    f.expectBuild("incremental", [ ...initial, "link" ]);
  });

  rebuiltTest("orphan cleanup waits for success and refuses reserved symlinks", f => {
    const orphan = deps + "removed.o.d.raw";
    f.put(orphan, "interrupted output");
    f.state("prepare");
    assert.equal(fs.existsSync(f.at(orphan)), true);
    const sentinel = f.put("sentinel", "keep");
    const temporary = f.at(receiptFile + "." + "c".repeat(24) + ".tmp");
    for (const link of [ temporary, f.at("build/.node-version") ]) {
      fs.symlinkSync(sentinel, link);
      assert.throws(() => f.state("finish"));
      assert.equal(fs.readFileSync(sentinel, "utf8"), "keep");
      assert.ok(fs.lstatSync(link).isSymbolicLink());
      fs.unlinkSync(link);
    }
  });

  buildTest("shared dependency flags preserve user flags and capture backdated system-header edits selectively", (f, t) => {
    const flags = execFileSync("bash", [ "-ec", 'source scripts/build-helpers.sh; source scripts/build-helpers.sh; printf "%s\\n%s" "$CFLAGS" "$CXXFLAGS"' ],
      { cwd: f.root, env: { ...f.env, CFLAGS: "-DFIXTURE_USER_C", CXXFLAGS: "-DFIXTURE_USER_CXX" }, encoding: "utf8" });
    assert.equal(flags, "-DFIXTURE_USER_C\n-DFIXTURE_USER_CXX");
    const sdk = tempDir(t, "mom-system-header-test-");
    const header = writeFile(path.join(sdk, "fixture-system.h"), "#define SYSTEM_A 5\n");
    f.env["CPPFLAGS"] = "-isystem " + sdk;
    f.put("native/a.c", "#include <fixture-system.h>\nint a(void) { return SYSTEM_A; }\n");
    f.build();
    const dep = fs.readFileSync(f.at(aDeps), "utf8");
    assert.ok(dep.includes(header));
    fs.writeFileSync(header, "#define SYSTEM_A 7\n");
    fs.utimesSync(header, new Date(0), new Date(0));
    for (let i = 0; i < 2; i++) { f.expectBuild(null, rebuiltA); }
  });

  buildTest("fixture-local node-gyp has a strict probe contract and identity changes invalidate", f => {
    const probe = f.at("fixture-gyp/bin/node-gyp");
    assert.throws(() => execFileSync(probe, [ "configure" ], { stdio: "pipe" }));
    assertCleanThenIncremental(f);
    f.put("fixture-gyp/package.json", '{"name":"node-gyp","version":"12.2.1"}');
    assertCleanThenIncremental(f);
    f.put("fixture-gyp/addon.gypi", '{"defines":["CHANGED"]}');
    assertCleanThenIncremental(f);
    assertCleanThenIncremental(f, { PATH: mkdir(f.at("extra-tools")) + path.delimiter + f.env["PATH"] });
  });

  buildTest("normalizer-only edits invalidate Linux recipes and immutable worker admission", f => {
    const fingerprint = entry.match(/^source_fingerprint\(\) \{[^]*?^\}/m)?.[0];
    const toolchain = entry.match(/^use_worker_toolchain\(\) \{[^]*?^\}/m)?.[0];
    const reuse = entry.match(/^case "\$\{MOM_REUSE_BUILT_WORKER:-0\}" in[^]*?^esac$/m)?.[0];
    assert.ok(fingerprint && toolchain && reuse);
    const shell = { cwd: f.root, env: { ...f.env, MOM_REUSE_BUILT_WORKER: "1", backend: "intel", default: "oneapi" },
      encoding: "utf8", timeout: 10000 };
    assertCleanThenIncremental(f);
    f.put("build/lin/Release/oneapi/mom.node", "fixture worker");
    const receipt = execFileSync("bash", [ "-ec", fingerprint + "\nsource_fingerprint oneapi" ], shell);
    f.put("build/lin/Release/oneapi/mom.node.sources.sha256", receipt);
    const admission = [ fingerprint, toolchain, reuse ].join("\n");
    expectRun("bash", [ "-ec", admission, "fixture-reuse", "true" ], shell);
    const normalizer = f.at("scripts/build-environment.js");
    // A code edit: recipe identities ignore comments and layout (build-source-inputs.js scriptSyntax).
    fs.appendFileSync(normalizer, '\nvoid "fixture recipe change";\n');
    fs.utimesSync(normalizer, new Date(0), new Date(0));
    expectRun("bash", [ "-ec", admission, "fixture-reuse", "true" ],
      { ...shell, status: 2, stderr: /source fingerprint differs/ });
    assertCleanThenIncremental(f);
  });

  cudaTest("the PearlHash V4 sm_120a toolchain is part of an NVIDIA build's configuration", f => {
    const cuda = (root, bitcode) => {
      f.put(root + "/nvvm/libdevice/libdevice.10.bc", bitcode);
      f.put(root + "/bin/ptxas", "#!/bin/sh\nexit 0\n", 0o755);
      return f.at(root);
    };
    assertCleanThenIncremental(f, { CUDA_PATH: cuda("cuda", "base") });
    // cxx-combined.sh builds the real V4 search only with this root, and a stub without it.
    assertCleanThenIncremental(f, { MOM_SM120A_CUDA_ROOT: cuda("cuda-12.9", "sm120a") });
    cuda("cuda-12.9", "sm120a changed");
    f.expectBuild("clean");
    delete f.env["MOM_SM120A_CUDA_ROOT"];
    f.expectBuild("clean");
  });

  buildTest("Gyp environment changes invalidate; custom nested include configurations rebuild conservatively", f => {
    assertCleanThenIncremental(f);
    assertCleanThenIncremental(f, { GYP_DEFINES: "mom_cuda_arch=nvidia_gpu_sm_90" });
    assertCleanThenIncremental(f, { npm_package_config_node_gyp_arch: "arm64" });
    f.env["npm_config_nodedir"] = f.at("alternate-node-sdk");
    f.expectBuild("clean");
    f.expectBuild("clean");
    delete f.env["npm_config_nodedir"];
    f.put("common.gypi", '{"includes":["custom/nested.gypi"]}');
    f.put("custom/nested.gypi", '{"defines":["INITIAL"]}');
    f.expectBuild("clean");
    f.putBackdated("custom/nested.gypi", '{"defines":["CHANGED"]}');
    f.expectBuild("clean");
  });

  rebuiltTest("interrupted same-input build retains valid partial objects; stale/missing outputs relink", f => {
    f.put("native/a.c", '#include "a.h"\nint a(void) { return 8; }\n');
    assert.equal(f.state("prepare"), "incremental");
    f.expectPaths(true, [ "build/" + bObject ]);
    // A killed compiler can recreate a dirty .o without replacing its old complete .d file.
    writeFiles(f.root, {
      ["build/" + aObject]: "interrupted compile",
      "build/Release/obj.target/mom.node": "interrupted link",
      "build/Release/mom.node": "interrupted copy",
    });
    f.expectBuild("incremental");
    assert.equal(f.events().filter(event => event === "b").length, 1);
    fs.unlinkSync(f.at("build/Release/mom.node"));
    f.build();
    f.put("build/Release/mom.node", "tampered output");
    f.build();
    assert.equal(f.events().filter(event => event === "b").length, 1);
    assert.equal(f.events().filter(event => event === "link").length, 4);
  });

  rebuiltTest("object or dependency-receipt corruption invalidates only that object before relinking", f => {
    f.put("build/" + aObject, "corrupt object");
    f.expectBuild(null, rebuiltA);
    f.put(aDeps, "deps_Release/obj.target/mom/native/a.o := ../native/a.c\n");
    f.expectBuild(null, [ ...rebuiltA, "a", "link" ]);
  });

  rebuiltTest("missing dependency coverage and malformed receipt fail closed; finish rejects concurrent source changes", f => {
    fs.unlinkSync(f.at(deps + "b.o.d"));
    f.expectBuild("clean");
    f.put(receiptFile, '{"schema":1}');
    f.expectBuild("clean");
    f.state("prepare");
    f.put("native/a.h", "#define A 19\n");
    assert.throws(() => f.state("finish"));
    assert.equal(fs.existsSync(f.at("build/.mom-content-pending.json")), true);
  });

  // A prepare-only build leaves no published output. A Makefile models a configured cache.
  function prepareTool(f, compiler) {
    return (mode, name, content) => {
      f.put("build/Makefile", "# fixture");
      if (name) { f.put(name, content); }
      assert.equal(f.state("prepare", compiler), mode);
    };
  }

  buildTest("SDK recipe and compiler bytes bind the selected tool without scanning unrelated installations", f => {
    const compiler = f.put("sdk/bin/compiler", "#!/bin/sh\nexit 0\n", 0o755);
    f.put("sdk/.mom-build-identity", "recipe-one");
    const alias = f.at("compiler-alias");
    fs.symlinkSync(compiler, alias);
    const prepare = prepareTool(f, alias);
    assert.equal(f.state("prepare", alias), "clean");
    prepare("incremental", "unselected-sdk/.mom-build-identity", "unrelated-recipe");
    f.put("sdk/.mom-build-identity", "recipe-two");
    assert.equal(f.state("prepare", alias), "clean");
    prepare("clean", "sdk/bin/compiler", "#!/bin/sh\nexit 1\n");
    const driver = f.put("llvm20/bin/clang++", "#!/bin/sh\nexit 0\n");
    f.put("sdk/etc/AdaptiveCpp/acpp-core.json", JSON.stringify({ "default-clang": driver }));
    assert.equal(f.state("prepare", alias), "clean");
    prepare("clean", "llvm20/bin/clang++", "#!/bin/sh\nexit 1\n");
    fs.unlinkSync(f.at("sdk/.mom-build-identity"));
    assert.equal(f.state("prepare", alias), "clean");
    prepare("incremental");
  });

  buildTest("optional dangling SDK library aliases are fingerprinted; selected missing tools still fail", f => {
    const compiler = f.put("sdk/bin/compiler", "#!/bin/sh\nexit 0\n");
    fs.mkdirSync(f.at("sdk/lib"));
    const library = f.at("sdk/lib/libLLVM-21.so");
    fs.symlinkSync("libLLVM.so.21.1", library);
    const prepare = prepareTool(f, compiler);
    assert.equal(f.state("prepare", compiler), "clean");
    prepare("incremental");
    fs.unlinkSync(library);
    fs.symlinkSync("libLLVM.so.21.2", library);
    assert.equal(f.state("prepare", compiler), "clean");
    prepare("clean", "sdk/lib/libLLVM.so.21.2", "repaired library");
    prepare("incremental");
    fs.unlinkSync(compiler);
    fs.symlinkSync("missing-compiler", compiler);
    assert.throws(() => f.state("prepare", compiler));
  });

  cudaTest("selected CUDA libdevice content changes invalidate and absent bitcode fails closed", f => {
    f.env["CUDA_PATH"] = f.at("sdk");
    const bitcode = f.put("sdk/nvvm/libdevice/libdevice.10.bc", "device-math-one");
    assertCleanThenIncremental(f);
    f.putBackdated("sdk/nvvm/libdevice/libdevice.10.bc", "device-math-two");
    f.expectBuild("clean");
    fs.unlinkSync(bitcode);
    assert.throws(() => f.state("prepare"));
  });

  buildTest("external dependency contents invalidate their object even with backdated mtimes", (f, t) => {
    const external = tempDir(t, "mom-external-header-test-");
    const header = writeFile(path.join(external, "sdk.h"), "#define SDK_VALUE 1\n");
    f.put("native/a.c", `#include "${header}"\nint a(void) { return SDK_VALUE; }\n`);
    f.build();
    fs.writeFileSync(header, "#define SDK_VALUE 2\n");
    fs.utimesSync(header, new Date(0), new Date(0));
    f.expectBuild(null, rebuiltA);
  });

  rebuiltTest("generated graph corruption cleans and symlinked outputs cannot be signed", f => {
    f.put("build/Makefile", "# corrupt generated graph");
    f.expectBuild("clean");
    const output = f.at("build/Release/mom.node");
    fs.unlinkSync(output);
    fs.symlinkSync(f.at("native/a.c"), output);
    assert.throws(() => f.state("prepare"));
  });

  // Keep the receipt consistent with the alternate dependency syntax so only the header edit invalidates a.o.
  function dependencyTest(name, value, lines) {
    rebuiltTest(name, f => {
      const file = f.put(aDeps, lines(f).join("\n")), state = f.receipt();
      state.objects[aObject].dependencies = fileDigest(file);
      f.put(receiptFile, JSON.stringify(state));
      f.putBackdated("native/a.h", `#define A ${value}\n`);
      f.expectBuild(null, rebuiltA);
    });
  }
  dependencyTest("modern Gyp command-first dependency files do not confuse := commands with : dependency rules", 11, () => [
    `cmd_${aObject} := cc -c ../native/a.c -o ${aObject}`, `${aObject}: ../native/a.c \\`, " ../native/a.h", "../native/a.h:", "",
  ]);
  dependencyTest("Gyp deps-variable format with continued absolute source-root headers remains selective", 17, f => [
    `deps_${aObject} := ../native/a.c \\`, " " + f.at("native/a.h"), "", `${aObject}: $(deps_${aObject})`, "",
  ]);
});

function fixture_2(t) {
  const root = tempDir(t, "mom-linux-llvm21-sdk-");
  const source = path.join(root, "source"), build = path.join(root, "build"), output = path.join(root, "output with spaces"),
    archive = path.join(root, archiveName), tools = { cmake: "/tools/cmake", ninja: "/tools/ninja", cc: "/intel/icx", cxx: "/intel/icpx" };
  for (const name of sourceDirectories) { fs.mkdirSync(path.join(source, name), { recursive: true }); }
  fs.mkdirSync(build, { recursive: true });
  return { root, source, build, output, archive, tools };
}

const consumerTools = [ "llc", "opt", "llvm-link", "llvm-mc", "llvm-dis", "llvm-objcopy" ];

// Keep the File API's source paths independent of the expected phase membership below.
function targetFixture(f) {
  const libraries = {
    LLVMCore: "lib/IR", LLVMSupport: "lib/Support", LLVMDemangle: "lib/Demangle",
    LLVMBinaryFormat: "lib/BinaryFormat", LLVMRemarks: "lib/Remarks", LLVMTargetParser: "lib/TargetParser",
    LLVMBitstreamReader: "lib/Bitstream/Reader", LLVMSupportParallel: "lib/Support/Parallel",
    LLVMNotSupport: "lib/Supportive", LLVMAnalysis: "lib/Analysis", LLVMBitReader: "lib/Bitcode/Reader",
    LLVMObject: "lib/Object", LLVMTransformUtils: "lib/Transforms/Utils", LLVMipo: "lib/IPO",
    LLVMCodeGen: "lib/CodeGen", LLVMPasses: "lib/Passes", LLVMLTO: "lib/LTO",
    LLVMX86CodeGen: "lib/Target/X86", LLVMX86AsmParser: "lib/Target/X86/AsmParser",
    LLVMNVPTXCodeGen: "lib/Target/NVPTX", LLVMNVPTXDesc: "lib/Target/NVPTX/MCTargetDesc",
    LLVMAMDGPUCodeGen: "lib/Target/AMDGPU", LLVMAMDGPUUtils: "lib/Target/AMDGPU/Utils", LLVMPrivate: "lib/Private",
    clangAAA: "../clang/lib/Tooling/Refactoring/Rename", clangBasic: "../clang/lib/Basic", clangAST: "../clang/lib/AST",
    clangSema: "../clang/lib/Sema", clangFrontend: "../clang/lib/Frontend", lldCommon: "../lld/Common",
  };
  const reply = path.join(f.build, ".cmake/api/v1/reply"), refs = [];
  fs.mkdirSync(reply, { recursive: true });
  function addTarget(name, source, type, artifact) {
    const build = "target-" + refs.length, jsonFile = build + ".json", file = path.join(reply, jsonFile);
    writeJson(file, { name, type, paths: { source, build }, artifacts: [{ path: artifact }]});
    refs.push({ id: name + ":" + type, jsonFile });
    return file;
  }
  for (const [ name, source ] of Object.entries(libraries)) {
    addTarget(name, source, "STATIC_LIBRARY", "lib/lib" + name + ".a");
  }
  addTarget("lld", "../lld/tools/lld", "EXECUTABLE", "bin/lld");
  const clangFile = addTarget("clang", "../clang/tools/driver", "EXECUTABLE", "bin/clang-21");
  for (const name of [ "llvm-config", "llvm-ar", "llvm-nm", "llvm-rc", "llvm-ml", "llc", "opt", "llvm-link", "llvm-mc",
    "llvm-dis", "llvm-objcopy", "llvm-readobj" ]) {
    addTarget(name, "../llvm/tools/" + name, "EXECUTABLE", "bin/" + name);
  }
  addTarget("llvm-tblgen", "../llvm/utils/TableGen", "EXECUTABLE", "bin/llvm-tblgen");
  addTarget("clang-tblgen", "../clang/utils/TableGen", "EXECUTABLE", "bin/clang-tblgen");
  writeJson(path.join(reply, "index-test.json"), { reply: { "codemodel-v2": { jsonFile: "codemodel.json" }}});
  writeJson(path.join(reply, "codemodel.json"), { paths: { source: path.join(f.source, "llvm"), build: f.build }, configurations: [{ targets: refs }]});

  const archives = Object.keys(libraries).filter(name => name !== "LLVMPrivate"),
    installs = [ ...archives, ...toolsComponents, "llvm-lib", "llvm-ranlib" ].map(name => "install-" + name),
    targets = new Map([ ...installs, ...metadataInstallTargets, "install-mom-distribution" ].map(name => [ name, []]));
  const readTargets = () => llvmStaticTargets(f.build, f.source);
  return { reply, clangFile, readTargets, graphTargets: readTargets(), targets };
}

function distributionFixture(t) {
  const f = fixture_2(t), model = targetFixture(f);
  return { f, model, selection: linuxDistributionSelection(model.graphTargets, model.targets, f.build) };
}

const sdkTest = fixtureTests({}, fixture_2);

test.describe("Public Linux LLVM 21 source SDK producer", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  sdkTest("pins the official source/compiler recipe and keeps the ABI export flags", f => {
    const plan = linuxLlvmSdkPlan(f.archive, f.output, f.tools, 8, "/sysroot/toolchain.cmake");
    assert.equal(archiveSha256, "4633a23617fa31a3ea51242586ea7fb1da7140e426bd62fc164261fe036aa142");
    assert.equal(path.basename(plan.archive), archiveName);
    assertProperties(plan, { jobs: 8, sourceOptionsFile: path.join(f.output, "llvm-host-source-options.cmake") });
    assert.ok(plan.configure.includes("-DCMAKE_TOOLCHAIN_FILE=/sysroot/toolchain.cmake"), "the glibc sysroot selects headers and libraries");
    assertIncludes(plan.configure, [
      "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + plan.sourceOptionsFile, "-DLLVM_ENABLE_PROJECTS=clang;lld", "-DLLVM_TARGETS_TO_BUILD=X86;NVPTX;AMDGPU",
      "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--export-dynamic", "-DLLVM_ENABLE_PIC=ON", "-DLLVM_ENABLE_PLUGINS=OFF",
      "-DLLVM_EXPORT_SYMBOLS_FOR_PLUGINS=OFF", "-DLLVM_ENABLE_LTO=OFF",
    ]);
    assert.equal(plan.configure.some(value => value.startsWith("-DLLD_INCLUDE_TESTS=")), false);
    assert.ok(plan.selectedConfigure.at(-1)?.includes("<generated-components>"));
    assert.throws(() => linuxLlvmSdkPlan(f.archive, f.output, { ...f.tools, cc: "/intel/clang" }, 2, "/sysroot/toolchain.cmake"), /Intel tools/);
    assert.throws(() => linuxLlvmSdkPlan(f.archive, f.output, f.tools, 33, "/sysroot/toolchain.cmake"), /jobs in 1\.\.32/);
  });

  sdkTest("generates a deferred source-scoped host shim with safe literal path quoting", f => {
    const source = path.join(f.root, "source with spaces ]]"), shim = llvmAmdgpulibCallsCompileOptionsShim(source);
    assertMatches(shim, [ /cmake_language\(DEFER CALL _mom_llvm_amdgpulibcalls_host_option\)/, /SOURCE \[=\[/ ]);
    assert.ok(shim.includes("APPEND PROPERTY COMPILE_OPTIONS [[-fno-builtin]]"));
    assert.match(shim, /source with spaces/);
    assert.throws(() => llvmAmdgpulibCallsCompileOptionsShim(path.join(f.root, "bad;source")), /canonical absolute/);
    assert.doesNotThrow(() => verifyCmakeVersion("cmake version 3.24.0\n"));
    assert.doesNotThrow(() => verifyCmakeVersion("cmake version 4.2.1\n"));
    assert.throws(() => verifyCmakeVersion("cmake version 3.23.9\n"), /3.24 or newer/);
    assert.throws(() => verifyCmakeVersion("unrecognized output"), /3.24 or newer/);
  });

  sdkTest("requires exactly AMDGPULibCalls.cpp to receive the host-only option", f => {
    const sourceFile = path.join(f.source, "llvm/lib/Target/AMDGPU/AMDGPULibCalls.cpp"),
      otherFile = path.join(f.source, "llvm/lib/Support/Other.cpp"), database = path.join(f.build, "compile_commands.json");
    const row = (file, flagged = false, suffix = "") => ({ directory: f.build, file,
      command: "icpx " + (flagged ? "-fno-builtin " : "") + "-c " + file + suffix });
    const sourceWithFlag = row(sourceFile, true), other = row(otherFile);
    const verify = () => verifyAmdgpulibCallsCompileFlag(f.build, f.source);
    writeJson(database, [ sourceWithFlag, other ]);
    assert.equal(verify().compileCommands, 2);
    writeJson(database, [ row(sourceFile), other ]);
    assert.throws(verify, /exactly one host-only/);
    writeJson(database, [ row(sourceFile, false, " -fno-builtin -fno-builtin") ]);
    assert.throws(verify, /exactly one host-only/);
    writeJson(database, [ sourceWithFlag, row(otherFile, false, ' -DOTHER="text -fno-builtin text"') ]);
    assert.equal(verify().compileCommands, 2);
    writeJson(database, [ row(sourceFile, false, String.raw` "\-fno-builtin"`) ]);
    assert.throws(verify, /exactly one host-only/);
    writeJson(database, [ sourceWithFlag, row(otherFile, true) ]);
    assert.throws(verify, /escaped/);
    writeJson(database, [ sourceWithFlag, sourceWithFlag ]);
    assert.throws(verify, /exactly one/);
  });

  sdkTest("rejects ambiguous File API indexes, malformed configurations and escaped targets", f => {
    const { reply, readTargets } = targetFixture(f), extra = path.join(reply, "index-extra.json");
    writeJson(extra, {});
    assert.throws(readTargets, /ambiguous LLVM 21 CMake File API index/);
    fs.unlinkSync(extra);
    const file = path.join(reply, "codemodel.json"), paths = { source: f.source, build: f.build };
    for (const configurations of [{ 0: { targets: []}, length: 1 }, [{ targets: {}}], [{}, {}]]) {
      writeJson(file, { paths, configurations });
      assert.throws(readTargets, /unexpected model/);
    }
    writeJson(file, { paths, configurations: [{ targets: [{ id: "test", jsonFile: "../outside.json" }]}]});
    assert.throws(readTargets, /Invalid LLVM 21 CMake target reference/);
  });

  sdkTest("rejects symlinked build artifacts", f => {
    const outside = path.join(f.root, "outside-file"); fs.writeFileSync(outside, "outside\n");
    const { readTargets } = targetFixture(f);
    fs.mkdirSync(path.join(f.build, "lib"), { recursive: true });
    fs.symlinkSync(outside, path.join(f.build, "lib", "libLLVMCore.a"));
    assert.throws(readTargets, /symlink|escapes/);
  });

  sdkTest("admits LLVM's sibling executable alias without permitting escaping or chained links", f => {
    const { clangFile, readTargets } = targetFixture(f),
      target = JSON.parse(fs.readFileSync(clangFile, "utf8")), binary = path.join(f.build, "bin/clang-21"),
      alias = path.join(f.build, "bin/clang");
    target.artifacts = [{ path: "bin/clang" }]; writeJson(clangFile, target);
    fs.mkdirSync(path.dirname(binary)); fs.writeFileSync(binary, "compiler\n");
    fs.symlinkSync("clang-21", alias);
    assert.equal(readTargets().find(row => row.name === "clang")?.artifact, alias);
    fs.rmSync(alias); fs.symlinkSync("../../outside", alias);
    assert.throws(readTargets, /alias|symlink|escapes/);
    fs.rmSync(alias); fs.symlinkSync("clang-next", alias); fs.symlinkSync("clang-21", path.join(f.build, "bin/clang-next"));
    assert.throws(readTargets, /alias|symlink|escapes/);
  });

  sdkTest("reads the pinned LLVM version through the upstream CMake include chain", f => {
    const llvmCmake = path.join(f.source, "llvm", "CMakeLists.txt"), versionModule = path.join(f.source, "cmake", "Modules", "LLVMVersion.cmake");
    fs.writeFileSync(llvmCmake, [
      // eslint-disable-next-line no-template-curly-in-string -- Literal upstream CMake expansion.
      "set(LLVM_COMMON_CMAKE_UTILS ${CMAKE_CURRENT_SOURCE_DIR}/../cmake)",
      // eslint-disable-next-line no-template-curly-in-string -- Literal upstream CMake expansion.
      "include(${LLVM_COMMON_CMAKE_UTILS}/Modules/LLVMVersion.cmake)", "",
    ].join("\n"));
    fs.mkdirSync(path.dirname(versionModule), { recursive: true });
    fs.writeFileSync(versionModule, "if(NOT DEFINED LLVM_VERSION_MAJOR)\n  set(LLVM_VERSION_MAJOR 21)\nendif()\n" +
      "if(NOT DEFINED LLVM_VERSION_MINOR)\n  set(LLVM_VERSION_MINOR 1)\nendif()\n" +
      "if(NOT DEFINED LLVM_VERSION_PATCH)\n  set(LLVM_VERSION_PATCH 8)\nendif()\n");
    assert.doesNotThrow(() => verifySourceVersion(f.source));
    fs.writeFileSync(versionModule, fs.readFileSync(versionModule, "utf8").replace("LLVM_VERSION_MAJOR 21", "LLVM_VERSION_MAJOR 22"));
    assert.throws(() => verifySourceVersion(f.source), /not 21\.1\.8: LLVM_VERSION_MAJOR/);
  });

  sdkTest("shares the exact pinned source membership and source hash across platforms", f => {
    for (const name of sourceDirectories) { fs.writeFileSync(path.join(f.source, name, "input.txt"), name + "\n"); }
    fs.writeFileSync(path.join(f.source, "LICENSE.TXT"), "license\n");
    const before = llvmSourceSnapshot(f.source);
    fs.writeFileSync(path.join(f.source, "libunwind/include", "compact_unwind_encoding.h"), "required source header\n");
    assert.notEqual(llvmSourceSnapshot(f.source).sha256, before.sha256);
    assert.throws(() => llvmSourceSnapshot(path.join(f.root, "missing-source")), /ENOENT/);
    fs.writeFileSync(path.join(f.source, "llvm", "new-member.txt"), "membership changed\n");
    assert.notEqual(llvmSourceSnapshot(f.source).sha256, before.sha256, "new source members invalidate the frozen input snapshot");
  });

  sdkTest("rejects missing source roots and marks content changes stale", f => {
    fs.writeFileSync(path.join(f.source, "LICENSE.TXT"), "license\n");
    fs.writeFileSync(path.join(f.source, "llvm", "input.txt"), "pinned\n");
    const pinned = llvmSourceSnapshot(f.source);
    fs.writeFileSync(path.join(f.source, "llvm", "input.txt"), "changed\n");
    assert.notDeepEqual(llvmSourceSnapshot(f.source), pinned);
    fs.rmSync(path.join(f.source, "libunwind/include"), { recursive: true });
    assert.throws(() => llvmSourceSnapshot(f.source), /Missing original LLVM 21 source directory: libunwind\/include/);
  });

  sdkTest("rejects unsafe archive catalogs and requires original libunwind headers", f => {
    const upstream = path.join(f.root, "llvm-project-21.1.8.src");
    for (const name of sourceDirectories) { fs.mkdirSync(path.join(upstream, name), { recursive: true }); }
    fs.writeFileSync(path.join(upstream, "LICENSE.TXT"), "license\n");
    const archive = path.join(f.root, "catalog.tar");
    const pack = () => expectRun("/usr/bin/tar", [ "-cf", archive, "--directory", f.root, "llvm-project-21.1.8.src" ]);
    pack();
    assert.ok(verifyArchiveCatalog(archive).members > 0);
    fs.rmSync(path.join(upstream, "libunwind/include"), { recursive: true });
    pack();
    assert.throws(() => verifyArchiveCatalog(archive), /omitted required source: libunwind\/include/);
  });

  test("derives installable archives, phase groups, and tool closure from CMake target metadata", t => {
    const { f, model, selection } = distributionFixture(t);
    assert.deepEqual(selection.components.includes("LLVMPrivate"), false, "uninstallable internals stay outside the SDK");
    // The sequence encodes dependency order. Each backend owns all its descendants.
    const expected = {
      "llvm-foundation": [ "LLVMBinaryFormat", "LLVMBitstreamReader", "LLVMCore", "LLVMDemangle",
        "LLVMRemarks", "LLVMSupport", "LLVMSupportParallel", "LLVMTargetParser" ],
      "llvm-core-analysis": [ "LLVMAnalysis", "LLVMBitReader", "LLVMObject" ],
      "llvm-core-optimization": [ "LLVMipo", "LLVMTransformUtils" ],
      "llvm-core-codegen": [ "LLVMCodeGen", "LLVMLTO", "LLVMNotSupport", "LLVMPasses" ],
      "llvm-x86": [ "LLVMX86AsmParser", "LLVMX86CodeGen" ],
      "llvm-nvptx": [ "LLVMNVPTXCodeGen", "LLVMNVPTXDesc" ],
      "llvm-amdgpu": [ "LLVMAMDGPUCodeGen", "LLVMAMDGPUUtils" ],
      "clang-base": [ "clangAST", "clangBasic" ],
      "clang-sema": [ "clangSema" ],
      "clang-frontend": [ "clangAAA", "clangFrontend" ],
    };
    const llvmNames = names => names.filter(name => name.startsWith("LLVM"));
    assert.deepEqual(llvmNames(selection.components), llvmNames(Object.values(expected).flat()).sort());
    assert.deepEqual(selection.tools.map(row => row.name), [ ...toolsComponents ]);
    assert.equal(toolsComponents.includes("llvm-mt"), false, "llvm-mt is not built with the pinned no-LibXml2 configuration");
    assert.deepEqual(selection.distributionComponents.filter(name => [ "llvm-lib", "llvm-ranlib" ].includes(name)),
      [ "llvm-lib", "llvm-ranlib" ], "the MoM distribution explicitly installs the source-defined archive aliases");
    assert.ok(selection.tools.some(row => row.name === "lld"), "ROCr assembly and AdaptiveCpp host links need the LLD driver, not just its archives");
    assert.ok(selection.tools.some(row => row.name === "llvm-readobj"), "the Windows native component admission needs LLVM's COFF reader");
    assert.equal(selection.components.includes("llvm-mca"), false);
    assert.deepEqual(selection.phases.map(row => row.name), [ ...Object.keys(expected), "lld", "tools" ]);
    assertRows(Object.entries(expected), ([ name, targets ]) =>
      assert.deepEqual(selection.phases.find(row => row.name === name)?.targets, targets, name));
    const phaseTargets = selection.phases.flatMap(row => row.targets);
    assert.deepEqual(phaseTargets.slice().sort(), selection.components);
    assert.equal(new Set(phaseTargets).size, phaseTargets.length, "every selected component belongs to exactly one phase");
    assert.ok(selection.archives.every(row => row.relativeArtifact.startsWith("lib/")));
    for (const name of toolsComponents) {
      const missingTool = new Map(model.targets); missingTool.delete("install-" + name);
      assert.throws(() => linuxDistributionSelection(model.graphTargets, missingTool, f.build), new RegExp("required source tool: " + name));
    }
    assert.throws(() => linuxDistributionSelection(model.graphTargets.filter(row => row.name !== "llvm-readobj"), model.targets, f.build),
      /required source tool: llvm-readobj/, "a missing CMake target must not create a partial SDK");
    const escapedSource = model.graphTargets.map(row => row.name === "LLVMX86CodeGen" ? { ...row, sourceDirectory: f.root } : row);
    assert.throws(() => linuxDistributionSelection(escapedSource, model.targets, f.build), /target source roots are inconsistent/,
      "architecture grouping must not admit LLVM target paths outside the selected source root");
    const wrongReadobjType = model.graphTargets.map(row => row.name === "llvm-readobj" ? { ...row, type: "STATIC_LIBRARY" } : row);
    assert.throws(() => linuxDistributionSelection(wrongReadobjType, model.targets, f.build),
      /required source tool: llvm-readobj/, "a non-executable target cannot stand in for the source reader");
  });

  sdkTest("captures the actual clang link command needed by the ABI evidence", f => {
    const phase = { name: "tools", targets: [ "clang" ], artifacts: []}, args = phaseBuildArgs(f.build, 8, phase),
      log = path.join(f.root, "build-tools.log"), linkCommand = f.tools.cxx + " -fPIC -Wl,--export-dynamic -o " + path.join(f.build, "bin/clang-21");
    assert.ok(args.includes("--verbose"), "the final tools phase must make Ninja print compiler/link commands");
    assert.deepEqual(args.slice(-3), [ "--", "-k", "0" ]);
    fs.writeFileSync(log, "[1/1] Linking CXX executable bin/clang-21\n");
    assert.throws(() => findClangLinkCommand(f.root, [ phase ], f.tools.cxx), /exactly one PIC Intel clang link/);
    fs.writeFileSync(log, linkCommand + "\n");
    assert.equal(findClangLinkCommand(f.root, [ phase ], f.tools.cxx).command, linkCommand);

    const read = fs.readSync;
    fs.readSync = (...args) => {
      fs.readSync = read;
      fs.appendFileSync(log, "more output\n");
      return Reflect.apply(read, fs, args);
    };
    try {
      assert.throws(() => findClangLinkCommand(f.root, [ phase ], f.tools.cxx), /changed during admission/);
    } finally { fs.readSync = read; }
  });

  fixtureTest("requires source-consumer LLVM tools in the generated graph", distributionFixture, ({ f, model, selection }) => {
    for (const name of consumerTools) {
      assert.ok(selection.tools.some(row => row.name === name), "the SDK requires its selected LLVM " + name);
      const missing = new Map(model.targets); missing.delete("install-" + name);
      assert.throws(() => linuxDistributionSelection(model.graphTargets, missing, f.build), new RegExp("required source tool: " + name));
    }
  });

  test("checks generated distribution and install metadata targets before any build", t => {
    const { f, selection } = distributionFixture(t),
      aliases = { "llvm-lib": "tools/llvm-ar/llvm-lib", "llvm-ranlib": "tools/llvm-ar/llvm-ranlib" },
      outputs = [ ...selection.archives, ...selection.tools ].map(row => row.relativeArtifact).concat(Object.values(aliases)).sort();
    const aliasRows = Object.entries(aliases).flatMap(([ name, edge ]) => [
      `build ${name}: phony ${edge}`,
      `build ${edge}: phony bin/${name} bin/llvm-ar`,
    ]);
    const rows = [ "build mom-distribution: phony " + outputs.join(" "), "build install-mom-distribution: phony install-all",
      ...selection.distributionComponents.map(name => "build install-" + name + ": phony install-" + name),
      ...aliasRows,
      ...metadataInstallTargets.map(name => "build " + name + ": phony install-metadata") ];
    const writeGraph = lines => fs.writeFileSync(path.join(f.build, "build.ninja"), lines.join("\n") + "\n");
    writeGraph(rows);
    assert.equal(verifyDistributionGraph(f.build, selection).install, "install-mom-distribution");
    assert.deepEqual(installTargets, [ "install-mom-distribution", ...metadataInstallTargets ]);
    const omitted = rows.filter(row => !row.startsWith("build install-clang-headers:"));
    for (const altered of [ omitted, omitted.concat("build install-new-component: phony install-new-component") ]) {
      writeGraph(altered);
      assert.throws(() => verifyDistributionGraph(f.build, selection), /does not match its target\/install graph/);
    }
  });

  test("audits only regular static archives and requires installed upstream headers and exports", t => {
    const { f, selection } = distributionFixture(t), prefix = path.join(f.root, "sdk");
    function install(name, contents) {
      const file = path.join(prefix, name);
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, contents);
    }
    for (const row of selection.archives) { install(row.relativeArtifact, "!<arch>\n"); }
    for (const name of [ "lib/cmake/llvm/LLVMConfig.cmake", "lib/cmake/clang/ClangConfig.cmake", "lib/cmake/lld/LLDConfig.cmake",
      "include/llvm/ADT/StringRef.h", "include/clang/AST/ASTContext.h", "include/lld/Common/Driver.h", "bin/clang", "bin/clang++" ]) {
      install(name, "present\n");
    }
    for (const row of selection.tools) { install(row.relativeArtifact, "tool\n"); }
    fs.symlinkSync("llvm-ar", path.join(prefix, "bin/llvm-lib"));
    fs.symlinkSync("llvm-ar", path.join(prefix, "bin/llvm-ranlib"));
    fs.symlinkSync("lld", path.join(prefix, "bin/lld-link"));
    fs.symlinkSync("lld", path.join(prefix, "bin/ld.lld"));

    const audit = () => auditLinuxLlvmPrefix(prefix, selection);
    assert.equal(audit().archives, selection.archives.length);
    function checkMissing(name, error) {
      const file = path.join(prefix, name), contents = fs.readFileSync(file);
      fs.rmSync(file);
      assert.throws(audit, error);
      fs.writeFileSync(file, contents);
    }
    for (const name of consumerTools) { checkMissing(path.join("bin", name), /omitted source tool output/); }
    for (const [ name, wrongTarget, error ] of [
      [ "bin/ld.lld", "clang-21", /linker driver alias/ ],
      [ "bin/llvm-lib", "../llvm-ar", /required tool alias/ ],
    ]) {
      const alias = path.join(prefix, name), target = fs.readlinkSync(alias);
      fs.rmSync(alias);
      assert.throws(audit, error);
      fs.symlinkSync(wrongTarget, alias);
      assert.throws(audit, error);
      fs.rmSync(alias);
      fs.symlinkSync(target, alias);
    }
    const unexpected = path.join(prefix, "lib/libUnexpected.a");
    fs.writeFileSync(unexpected, "!<arch>\n");
    assert.throws(audit, /archive set differs/);
    fs.rmSync(unexpected);
    checkMissing("include/lld/Common/Driver.h", /omitted required upstream export\/header/);
    const archive = path.join(prefix, selection.archives[0]?.relativeArtifact || "");
    assert.ok(archive.startsWith(prefix + path.sep));
    const archiveContents = fs.readFileSync(archive);
    fs.writeFileSync(archive, "corrupt\n");
    assert.throws(audit, /not a regular static archive/);
    fs.writeFileSync(archive, archiveContents);
    const escaped = path.join(prefix, "escaping-link");
    fs.symlinkSync(path.join(f.root, "outside"), escaped);
    assert.throws(audit, /escaping symlink/);
    fs.rmSync(escaped);
    let deep = prefix;
    for (let index = 0; index < 65; index++) { deep = path.join(deep, "d"); fs.mkdirSync(deep); }
    assert.throws(audit, /output inventory exceeds bounds/);
  });

  sdkTest("parses CMake cache values without losing list order", f => {
    const file = path.join(f.root, "CMakeCache.txt");
    fs.writeFileSync(file, "# generated\nLLVM_ENABLE_PROJECTS:STRING=clang;lld\nCMAKE_EXE_LINKER_FLAGS:STRING=-Wl,--export-dynamic\n");
    const cache = cmakeCache(file);
    assert.equal(cache.get("LLVM_ENABLE_PROJECTS"), "clang;lld");
    assert.equal(cache.get("CMAKE_EXE_LINKER_FLAGS"), "-Wl,--export-dynamic");
  });
});

const patchSource = path.join(repo, "scripts/patches/rocm-hip-headers-only.patch");
let serial = 0;

function hash(file) { return sha256(fs.readFileSync(file)); }
function write(file, contents) { return writeFile(file, contents, { flag: "wx" }); }
function mapSha(files) { return sha256(JSON.stringify(files)); }

function fixture_1(t, duplicateRequired = false) {
  const suffix = "ci-" + String(Date.now()).slice(-8) + String(process.pid).slice(-4) + String(++serial) + "-88",
    sourceRoot = path.join("/tmp", "mom-native-rocm-hip-headers-" + suffix),
    sourceCohortRoot = path.join("/tmp", "mom-native-rocm-prerequisites-" + suffix),
    consumerRoot = path.join("/tmp", "native-rocm-hip-headers-" + suffix),
    outputParent = plainTempDir(t, "mom-rocm-hip-headers-test-", "/tmp"),
    outputRoot = path.join(outputParent, path.basename(consumerRoot)), archivePath = outputParent + ".tar", pins = gitSourceComponents("rocm"),
    hipPin = pins["hip"], clrPin = pins["clr"];
  assert.ok(hipPin && clrPin);
  const hipRevision = hipPin.revision, clrRevision = clrPin.revision;
  for (const root of [ sourceRoot, sourceCohortRoot, consumerRoot ]) { assert.equal(fs.existsSync(root), false, "fixture root collision"); }
  fs.mkdirSync(path.join(sourceRoot, "source/roots"), { recursive: true });
  fs.mkdirSync(path.join(sourceCohortRoot, "roots/clr"), { recursive: true });
  fs.mkdirSync(path.join(sourceRoot, "patches"), { recursive: true });
  const requiredFiles = Array.from({ length: 16 }, (_, index) => "hip/required" + String(index).padStart(2, "0") + ".h"),
    required = duplicateRequired ? [ ...requiredFiles, ...requiredFiles.slice(0, 1) ] : requiredFiles,
    cmake = "set(HIPRTC_HEADERS\n" + required.map(name => String.fromCharCode(36) + "{HIP_COMMON_INCLUDE_DIR}/" + name).join("\n") + "\n)\n",
    cmakeFile = path.join(sourceRoot, "source/clr-hipamd/src/hiprtc/CMakeLists.txt");
  write(cmakeFile, cmake);
  write(path.join(sourceRoot, "source/clr-hipamd/CMakeLists.txt"), "patched HIP CMake fixture\n");
  for (const name of [ "hip/hip_runtime_api.h", "hip/hiprtc.h", "hip/amd_detail/amd_fixture.h", ...requiredFiles ]) {
    const source = name.includes("amd_detail") ? "clr-hipamd" : "hip-common";
    const header = write(path.join(sourceRoot, "include", name), "/* " + name + " */\n");
    write(path.join(sourceRoot, "source", source, "include", name), fs.readFileSync(header, "utf8"));
  }
  const generated = path.join(sourceRoot, "build/include/hip/hip_version.h");
  write(generated, "#define HIP_VERSION_MAJOR 7\n");
  write(path.join(sourceRoot, "include/hip/hip_version.h"), fs.readFileSync(generated, "utf8"));
  const patchCopy = path.join(sourceRoot, "patches/rocm-hip-headers-only.patch"); fs.copyFileSync(patchSource, patchCopy);
  const patchSha = hash(patchSource), sourceFiles = sdkSourceFiles(path.join(sourceRoot, "include"));
  const patchTarget = path.join(sourceRoot, "source/clr-hipamd/CMakeLists.txt"), patchTargetSha = hash(patchTarget),
    commonMap = sdkSourceFiles(path.join(sourceRoot, "source/hip-common")), clrMap = sdkSourceFiles(path.join(sourceRoot, "source/clr-hipamd")),
    git = [ "/usr/bin/git", "-C", path.join(sourceRoot, "source/clr-hipamd"), "apply", "-p2" ];
  for (const step of [ "check", "apply" ]) {
    const command = [ ...git, ...(step === "check" ? [ "--check" ] : []), "--", patchCopy ];
    write(path.join(sourceRoot, "patches", step + ".json"), JSON.stringify({ command, status: 0, signal: null, error: null, stdout: "", stderr: "" }) + "\n");
  }
  write(path.join(sourceRoot, "cmake-configure.log"), "configure succeeded\n");
  const prefix = path.join(sourceRoot, "build/install-prefix"), command = [ "/usr/bin/cmake", "-S", path.join(sourceRoot, "source/clr-hipamd"),
      "-B", path.join(sourceRoot, "build"), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_INSTALL_PREFIX=" + prefix,
      "-DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icx", "-DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx",
      "-DHIP_COMMON_DIR=" + path.join(sourceRoot, "source/hip-common"), "-DHIP_PLATFORM:STRING=amd", "-DHIP_RUNTIME:STRING=none",
      "-DHIPCC_BIN_DIR:STRING=", "-DHIP_OFFICIAL_BUILD:BOOL=ON", "-DROCM_PATH=" + prefix ],
    pkg = { version: 1, pins: { hip: hipRevision, clr: clrRevision }, sourceExports: {
      hipCommon: { root: "source/hip-common", revision: hipRevision, fileCount: Object.keys(commonMap).length,
        filesSha256: mapSha(commonMap), treeSha256: "2".repeat(64) },
      clrHipamd: { root: "source/clr-hipamd", revision: clrRevision, treeish: clrRevision + ":hipamd", fileCount: Object.keys(clrMap).length,
        filesSha256: "3".repeat(64), treeSha256: "4".repeat(64), afterPatch: { fileCount: Object.keys(clrMap).length, filesSha256: mapSha(clrMap) }}},
    patch: { path: "patches/rocm-hip-headers-only.patch", sha256: patchSha, stripComponents: 2,
      target: "source/clr-hipamd/CMakeLists.txt", originalSha256: "6".repeat(64), patchedSha256: patchTargetSha,
      checkLog: "patches/check.json", applyLog: "patches/apply.json" },
    configure: { command, environment: { GIT_DIR: path.join(sourceCohortRoot, "roots/clr") }, configureOnly: true,
      log: "cmake-configure.log", logSha256: hash(path.join(sourceRoot, "cmake-configure.log")), status: 0 },
    hiprtcCmake: { path: "source/clr-hipamd/src/hiprtc/CMakeLists.txt", sha256: hash(cmakeFile) },
    generatedHeader: { path: "build/include/hip/hip_version.h", sha256: hash(generated) }, files: sourceFiles,
    requiredHiprtcHeaders: required, buildOnly: true, publicationQualified: false };
  const packagePath = path.join(sourceRoot, "header-package.json"); write(packagePath, JSON.stringify(pkg, null, 2) + "\n");
  t.after(() => {
    fs.rmSync(archivePath, { force: true });
    for (const root of [ sourceRoot, sourceCohortRoot, consumerRoot ]) { fs.rmSync(root, { recursive: true, force: true }); }
  });
  return { sourceRoot, consumerRoot, outputRoot, outputParent, archivePath, packagePath, package: pkg, required, sourceFiles,
    exportHeaders: () => exportRocmHipHeaders(sourceRoot, outputRoot, suffix) };
}

function exportAndRestore(f) {
  const exported = f.exportHeaders();
  const rootName = path.basename(f.outputRoot);
  nativeCi.packState(f.archivePath, f.outputParent, [ rootName ]);
  fs.rmSync(f.outputRoot, { recursive: true });
  nativeCi.extractState(f.archivePath, "/tmp", [ rootName ]);
  const read = () => rocmHipHeaderInputs(f.consumerRoot, { handoffSha256: exported.handoffSha256 });
  return { exported, admitted: read(), read };
}

const headersTest = fixtureTests({}, fixture_1);

test.describe("ROCm HIP header handoff", { skip: process.platform !== "linux" && "Linux cross-build header transport" }, () => {
  headersTest("exports original manifest and headers byte-for-byte and admits the same run", f => {
    const { exported, admitted } = exportAndRestore(f);
    assertFields(admitted, {
      include: path.join(f.consumerRoot, "include"), manifestSha256: hash(path.join(f.consumerRoot, "header-package.json")),
      handoffSha256: exported.handoffSha256, sourceRoot: f.sourceRoot, fileCount: Object.keys(f.sourceFiles).length,
    });
    assertRows(Object.entries(f.sourceFiles), ([ name, sha256 ]) =>
      assert.equal(admitted.files[path.join(admitted.include, ...name.split("/"))], sha256));
    assert.equal(admitted.files[path.join(f.consumerRoot, "header-package.json")], admitted.manifestSha256);
    assert.equal(fs.readFileSync(path.join(f.consumerRoot, "header-package.json"), "utf8"), fs.readFileSync(f.packagePath, "utf8"));
  });

  headersTest("rejects writing the state tar inside a selected input before creating it", f => {
    const rootName = path.basename(f.outputRoot);
    f.exportHeaders();
    const archiveInsideInput = path.join(f.outputRoot, "inside.tar");
    assert.throws(() => nativeCi.packState(archiveInsideInput, f.outputParent, [ rootName ]), /outside its inputs/);
    assert.equal(fs.existsSync(archiveInsideInput), false);
  });

  test("preserves a repeated CMake-required header without duplicating its payload file", t => {
    const f = fixture_1(t, true), { exported, admitted } = exportAndRestore(f);
    assert.equal(f.required.length, 17);
    assert.equal(new Set(f.required).size, 16);
    assert.equal(f.required[f.required.length - 1], f.required[0]);
    assert.equal(admitted.fileCount, Object.keys(f.sourceFiles).length);
    assert.equal(Object.keys(admitted.files).length, Object.keys(f.sourceFiles).length + 1);
    assert.equal(admitted.handoffSha256, exported.handoffSha256);
  });

  headersTest("rejects an unpinned handoff or a noncanonical consumer root", f => {
    const { exported } = exportAndRestore(f);
    assert.throws(() => rocmHipHeaderInputs(f.consumerRoot, { handoffSha256: "0".repeat(64) }), /external hash pin/);
    assert.throws(() => rocmHipHeaderInputs(f.outputParent, { handoffSha256: exported.handoffSha256 }), /canonical run path/);
  });

  headersTest("rejects mismatched upstream revisions and changed HIPRTC CMake source before copying", (f, t) => {
    f.package.pins.hip = "0".repeat(40);
    fs.writeFileSync(f.packagePath, JSON.stringify(f.package));
    assert.throws(f.exportHeaders, /pinned build-only/);
    const other = fixture_1(t), cmake = path.join(other.sourceRoot, "source/clr-hipamd/src/hiprtc/CMakeLists.txt");
    fs.appendFileSync(cmake, "# stale\n");
    assert.throws(other.exportHeaders, /source exports/);
  });

  testRows("rejects a changed header, package receipt, and unlisted extra payload", [
    [ "include/hip/hiprtc.h", "changed\n", "a", /package|payload/ ],
    [ "header-package.json", " ", "a", /external hash pin|package/ ],
    [ "include/hip/unlisted.h", "extra\n", "wx", /manifest/ ],
  ], ([ name, data, flag, pattern ], t) => {
    const f = fixture_1(t), { read } = exportAndRestore(f);
    fs.writeFileSync(path.join(f.consumerRoot, name), data, { flag });
    assert.throws(read, pattern);
  });

  headersTest("rejects rewritten manifests even when a caller supplies their new digest", f => {
    const { exported } = exportAndRestore(f), handoffFile = path.join(f.consumerRoot, "handoff.json"),
      handoff = readJson(handoffFile);
    handoff.recipe.graph["scripts/native-rocm-hip-headers.js"] = "0".repeat(64);
    fs.chmodSync(handoffFile, 0o644); fs.writeFileSync(handoffFile, JSON.stringify(handoff, null, 2) + "\n");
    assert.notEqual(hash(handoffFile), exported.handoffSha256);
    assert.throws(() => rocmHipHeaderInputs(f.consumerRoot, { handoffSha256: hash(handoffFile) }), /recipe/);
  });

  headersTest("rejects a top-level payload outside the exact handoff root", (f, t) => {
    const { read } = exportAndRestore(f);
    write(path.join(f.consumerRoot, "unexpected.json"), "{}\n");
    assert.throws(read, /top-level members/);
    const linked = fixture_1(t), { read: readLinked } = exportAndRestore(linked);
    try {
      fs.symlinkSync(path.join(linked.consumerRoot, "header-package.json"), path.join(linked.consumerRoot, "unexpected-link"));
    } catch {
      t.skip("symbolic links are unavailable on this filesystem");
      return;
    }
    assert.throws(readLinked, /top-level members/);
  });

  testCases([
    [ "rejects a configure receipt that did not succeed", /successful configure-only/, f => { f.package.configure.status = 1; } ],
    [ "rejects a patch pin for different source bytes", /reviewed source patch/, f => { f.package.patch.sha256 = "0".repeat(64); } ],
    [ "rejects duplicate CMake overrides instead of accepting a later runtime value", /configure command differs/,
      f => f.package.configure.command.push("-DHIP_RUNTIME:STRING=hip") ],
    [ "rejects a package that omits a HIPRTC-required header", /not covered by the package map/, f => {
      assert.ok(f.required[0]);
      delete f.package.files[f.required[0]];
    } ],
  ], (t, pattern, change) => {
    const f = fixture_1(t);
    change(f);
    writeJson(f.packagePath, f.package, true);
    assert.throws(f.exportHeaders, pattern);
  });

  headersTest("requires clean process evidence for a status-zero patch check", f => {
    const log = path.join(f.sourceRoot, "patches/check.json"), valid = readJson(log),
      invalidRows = [{ signal: "SIGTERM" }, { error: "spawn failed" }, { stdout: 0 }, { stderr: null }];
    for (const invalid of invalidRows) {
      fs.writeFileSync(log, JSON.stringify({ ...valid, ...invalid }) + "\n");
      assert.throws(f.exportHeaders, /patch receipt did not pass/);
    }
  });

  test("rejects symbolic links, hard links, excessive file size, and overdeep trees", t => {
    function restored() {
      const f = fixture_1(t), { read } = exportAndRestore(f);
      const include = path.join(f.consumerRoot, "include"), hip = path.join(include, "hip");
      return { read, include, hip, header: path.join(hip, "hiprtc.h") };
    }
    const symlink = restored();
    fs.unlinkSync(symlink.header);
    fs.symlinkSync("hip_runtime_api.h", symlink.header);
    assert.throws(symlink.read, /symbolic link/);
    const hardlink = restored();
    try { fs.linkSync(path.join(hardlink.hip, "hip_runtime_api.h"), path.join(hardlink.hip, "alias.h")); } catch { t.skip("hard links are unavailable on this filesystem"); return; }
    assert.throws(hardlink.read, /singly-linked/);
    const oversized = restored();
    fs.truncateSync(oversized.header, 8 * 1024 * 1024 + 1);
    assert.throws(oversized.read, /bounded/);
    const deep = restored(), dirs = Array.from({ length: 17 }, (_, i) => "d" + i);
    write(path.join(deep.include, ...dirs, "too-deep.h"), "x\n");
    assert.throws(deep.read, /depth/);
  });
});

const config = (target = "win32") => ({ version: 1, target, source: "/source", clr: "/clr", llvm: "/llvm", cmake: "/cmake", hipHeaders: "/headers" });
const list = (rows = Array.from({ length: 16 }, (_, i) => "${HIP_COMMON_INCLUDE_DIR}/hip/file" + i + ".h")) => "set(HIPRTC_HEADERS\n" + rows.join("\n") + "\n)\n"; // eslint-disable-line no-template-curly-in-string -- Literal pinned CMake syntax.

test.describe("Native ROCm target ABI recipe", { skip: process.platform !== "linux" }, () => {
  test("Windows device libraries use upstream's short-wchar setting", () => { assert.ok(resourcePlan(config(), "/new", 2).configure.includes("-DCLANG_OPTIONS_APPEND=-fshort-wchar")); });
  test("Linux retains its existing wchar ABI", () => { assert.ok(resourcePlan(config("linux"), "/new", 2).configure.includes("-DCLANG_OPTIONS_APPEND=")); });
  test("device-only HIPRTC preprocessing explicitly selects the Windows auxiliary target", () => { assert.ok(resourcePlan(config(), "/new", 2).preprocess.includes("--target=x86_64-pc-windows-msvc")); });
  test("Linux preprocessing cannot accidentally borrow Windows typedefs", () => { assert.ok(resourcePlan(config("linux"), "/new", 2).preprocess.includes("--target=x86_64-unknown-linux-gnu")); });
  test("headers used by preprocessing produce compiler dependency evidence", () => { const p = resourcePlan(config(), "/new", 2); assert.ok(p.preprocess.includes("-dependency-file")); assert.ok(p.preprocess.includes("-sys-header-deps")); assert.ok(p.preprocess.includes("/new/hipRTC.d")); });
  test("original device libraries, not a hand-rewritten metadata pass, are compiled", () => { const p = resourcePlan(config(), "/new", 2); assert.ok(p.compile.includes("rocm-device-libs")); assert.ok(p.configure.includes("/new/source/device")); });
  test("no build command executes a target binary or discovers a GPU", () => { const p = resourcePlan(config(), "/new", 2); assert.equal([ p.configure, p.compile, p.preprocess ].flat().some(s => /\.exe$|nvidia-smi|rocminfo|qemu|--device/.test(s)), false); });
  test("ROCm autodetection cannot import a coinstalled package", () => { assert.ok(resourcePlan(config(), "/new", 2).configure.includes("-DCMAKE_DISABLE_FIND_PACKAGE_ROCM=ON")); });
  test("explicit tools and output paths remain separate arguments with spaces", () => { const c = config(); c.llvm = "/llvm path"; const p = resourcePlan(c, "/new output", 2); assert.equal(p.preprocess[0], "/llvm path/bin/clang"); assert.ok(p.preprocess.includes("/new output/hipRTC_header.h")); });
  test("unsupported and missing release targets are rejected", () => { for (const target of [ "", "darwin", "windows", "host" ]) { assert.throws(() => validateConfig(config(target)), /explicit/); } });
  test("unknown fields cannot select an unreviewed ABI override", () => { assert.throws(() => validateConfig({ ...config(), flags: "-Doverride" }), /explicit/); });
  test("missing, relative and interpolated paths fail before output mutation", () => { for (const source of [ "", "relative", "/bad;list", "/bad\npath", "/bad${value}", '/bad"path' ]) { assert.throws(() => validateConfig({ ...config(), source }), /literal/); } }); // eslint-disable-line no-template-curly-in-string -- Negative CMake syntax.
  test("the upstream header-list generator's whitespace limitation is explicit", () => { assert.throws(() => validateConfig({ ...config(), hipHeaders: "/headers path" }), /literal/); });
  test("parallelism stays finite and bounded", () => { for (const jobs of [ 0, 17, 1.5, NaN, Infinity ]) { assert.throws(() => resourcePlan(config(), "/new", jobs), /jobs/); } });
  test("resource production needs explicit build-only admission", () => { assert.throws(() => buildResources(config(), "/missing", {}), /BUILD_ONLY/); });
  test("CLI without arguments starts no source or compiler work", () => { const r = spawnSync_1(process.execPath, [ path.resolve(__dirname, "../scripts/build-native-rocm-resources.js") ], { encoding: "utf8", timeout: 5000 }); assert.equal(r.status, 1); assert.match(r.stderr, /Usage:/); assert.equal(r.stdout, ""); });
});

test.describe("Native ROCm resource host compiler selection", { skip: process.platform !== "linux" }, () => {
  const hostCompilers = { cc: "/opt/intel/oneapi/compiler/2026.2/bin/icx", cxx: "/opt/intel/oneapi/compiler/2026.2/bin/icpx" };
  testRows("the build-time host helper uses the selected compiler without changing device commands", [ "linux", "win32" ], (target) => {
    const baseline = resourcePlan(config(target), "/new", 2), selected = resourcePlan({ ...config(target), hostCompilers }, "/new", 2);
    assert.deepEqual(selected.hostCompilers, hostCompilers);
    assert.ok(selected.configure.includes("-DCMAKE_C_COMPILER=" + hostCompilers.cc));
    assert.ok(selected.configure.includes("-DCMAKE_CXX_COMPILER=" + hostCompilers.cxx));
    assert.deepEqual(selected.preprocess, baseline.preprocess);
    assert.equal(selected.clang, baseline.clang);
    assert.deepEqual(selected.configure.filter(arg => !/^-DCMAKE_C(?:XX)?_COMPILER=/.test(arg)),
      baseline.configure.filter(arg => !/^-DCMAKE_C(?:XX)?_COMPILER=/.test(arg)));
  });
  testValue("an absent override retains the SDK host compiler pair",
    assert.deepEqual, () => resourcePlan(config(), "/new", 1).hostCompilers, { cc: "/llvm/bin/clang", cxx: "/llvm/bin/clang++" });
  testRows("incomplete, nonliteral and extra host compiler selections fail before output mutation",
    () => [ null, {}, { cc: hostCompilers.cc }, { ...hostCompilers, extra: "/tool" },
      { ...hostCompilers, cxx: "relative" }, { ...hostCompilers, cc: "/bad;command" }, { ...hostCompilers, cxx: "/bad\ncommand" }],
    (pair) => assert.throws(() => validateConfig({ ...config(), hostCompilers: pair }), /compilers|literal/));
});

test.describe("Native HIPRTC original header membership", () => {
  test("common header references resolve inside the selected package", () => { assert.equal(hiprtcHeaders(list(), "/headers")[0], path.join("/headers", "hip/file0.h")); });
  test("CLR include references use the same complete selected header cohort", () => { assert.equal(hiprtcHeaders(list(Array(16).fill("${PROJECT_SOURCE_DIR}/include/hip/a.h")), "/headers")[0], path.join("/headers", "hip/a.h")); }); // eslint-disable-line no-template-curly-in-string -- Pinned CMake syntax.
  test("repeated upstream members retain their order rather than being curated", () => { const rows = hiprtcHeaders(list(Array(16).fill("${HIP_COMMON_INCLUDE_DIR}/hip/a.h")), "/headers"); assert.equal(rows.length, 16); assert.equal(new Set(rows).size, 1); }); // eslint-disable-line no-template-curly-in-string -- Pinned CMake syntax.
  test("missing or truncated upstream declarations fail", () => { for (const text of [ "", "set(HIPRTC_HEADERS\n", list([]), list(Array(129).fill("x")) ]) { assert.throws(() => hiprtcHeaders(text, "/headers"), /header/); } });
  for (const member of [ "/outside.h", "${OTHER}/hip/a.h", "${HIP_COMMON_INCLUDE_DIR/hip/a.h", "${HIP_COMMON_INCLUDE_DIR}/hip/../a.h", "${HIP_COMMON_INCLUDE_DIR}/hip/a.h;extra", "${HIP_COMMON_INCLUDE_DIR}/hip/a.h)" ]) { // eslint-disable-line no-template-curly-in-string -- Negative literal CMake syntax.
    test("nonliteral or escaping member is refused: " + member, () => { const rows = Array(16).fill(member); assert.throws(() => hiprtcHeaders(list(rows), "/headers"), /Nonliteral/); });
  }
  test("header root aliases cannot be shell or CMake fragments", () => { for (const root of [ "relative", "/bad;root", "/bad\nroot", "/with space" ]) { assert.throws(() => hiprtcHeaders(list(), root), /absolute/); } });
});

test.describe("Native HIPRTC actual cross-preprocessor ABI regression", () => {
  const clang = "/usr/lib/llvm-21/bin/clang";
  for (const target of [ "linux", "win32" ]) {
    test(target + " HIPRTC preprocessing keeps supplied headers without an installed HIP runtime", { skip: process.platform !== "linux" || !fs.existsSync(clang) }, t => {
      const root = tempDir(t, "mom-hiprtc-no-runtime-");
      const headers = path.join(root, "headers"), supplied = path.join(headers, "hip", "supplied.h");
      fs.mkdirSync(path.dirname(supplied), { recursive: true });
      const targetGuard = target === "win32" ? "#if !defined(_WIN32)\n#error expected the Windows target ABI\n#endif\n" :
        "#if defined(_WIN32)\n#error expected the Linux target ABI\n#endif\n";
      fs.writeFileSync(supplied, targetGuard + "typedef __SIZE_TYPE__ hiprtc_size_t;\n" +
        "namespace __hip_internal {\n  typedef unsigned long size_t;\n}\nsize_t amd_dbgapi_get_build_id();\n");
      fs.writeFileSync(path.join(root, "hipRTC_header.h"), "#include <hip/supplied.h>\n");
      const c = { ...config(target), llvm: path.dirname(path.dirname(clang)), hipHeaders: headers }, plan = resourcePlan(c, root, 1);
      const args = plan.preprocess.slice(1); args.splice(args.indexOf("-nogpulib") + 1, 0, "--hip-path=/nonexistent/mom-hip-probe");
      const r = spawnSync_1(clang, args, { encoding: "utf8", timeout: 10000, maxBuffer: 1 << 20 });
      assert.equal(r.status, 0, r.error?.message || r.stderr);
      const generated = fs.readFileSync(path.join(root, "hipRTC"), "utf8");
      const dependencies = fs.readFileSync(path.join(root, "hipRTC.d"), "utf8");
      assert.match(dependencies, /hip\/supplied\.h/);
      assert.ok(dependencies.includes(plan.hipRuntimeWrapper), "the compiler-owned wrapper remains in the dependency receipt");
      const wrapperSize = generated.search(/^typedef [^\n;]*\bsize_t;$/m), firstSizeUse = generated.indexOf("size_t amd_dbgapi_get_build_id");
      assert.ok(wrapperSize >= 0 && wrapperSize < firstSizeUse,
        "the generated HIPRTC header must retain the compiler wrapper's global size_t before upstream declarations");
      const check = spawnSync_1(clang, [ "--target=" + plan.target, "--offload-arch=gfx900", "--cuda-device-only", "-nogpulib", "-nogpuinc",
        "-D__HIPCC_RTC__", "-D__HIP_PLATFORM_AMD__", "-x", "hip", "-std=c++17", "-fsyntax-only", "-include", path.join(root, "hipRTC"), "-" ],
      { input: 'static_assert(__is_same(size_t, __SIZE_TYPE__), "HIPRTC size_t ABI");\n' +
        'static_assert(__is_same(hiprtc_size_t, __SIZE_TYPE__), "HIPRTC supplied-header ABI");\n', encoding: "utf8", timeout: 10000, maxBuffer: 1 << 20 });
      assert.equal(check.status, 0, check.error?.message || check.stderr);
    });
  }
  test("Windows generation passes the real type check while the former Linux-host generation fails", { skip: process.platform !== "linux" || !fs.existsSync(clang) }, t => {
    const root = tempDir(t, "mom-hiprtc-abi-");
    fs.writeFileSync(path.join(root, "hipRTC_header.h"), "typedef __SIZE_TYPE__ size_t;\n");
    for (const target of [ "linux", "win32" ]) {
      const c = { ...config(target), llvm: path.dirname(path.dirname(clang)), hipHeaders: root };
      const plan = resourcePlan(c, root, 1), r = spawnSync_1(clang, plan.preprocess.slice(1), { encoding: "utf8", timeout: 10000, maxBuffer: 1 << 20 });
      assert.equal(r.status, 0, r.error?.message || r.stderr);
      assert.match(fs.readFileSync(path.join(root, "hipRTC.d"), "utf8"), /hipRTC_header\.h/);
      const check = spawnSync_1(clang, [ "--target=x86_64-pc-windows-msvc", "--offload-arch=gfx900", "--cuda-device-only", "-nogpulib", "-nogpuinc", "-D__HIPCC_RTC__", "-D__HIP_PLATFORM_AMD__", "-x", "hip", "-std=c++17", "-fsyntax-only", "-include", path.join(root, "hipRTC"), "-" ], { input: 'static_assert(__is_same(size_t, __SIZE_TYPE__), "HIPRTC size_t ABI");\n', encoding: "utf8", timeout: 10000, maxBuffer: 1 << 20 });
      assert.equal(check.status, target === "win32" ? 0 : 1, check.error?.message || check.stderr);
      if (target === "linux") { assert.match(check.stderr, /typedef redefinition|HIPRTC size_t ABI/); }
    }
  });
});
