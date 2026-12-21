"use strict";

const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"),
  path = require("node:path");
const { compilerTools, localFixture, scopedLaunch } = require("./common/local-native-scope");
const { buildLocalLinuxJitSdk, localJitSdkPaths, localJitSdkContextFromWorkspace, localJitSdkContext,
  localJitSdkConfig, localJitSdkPhasePrefix, runLocalJitSdkChild } =
  require("../scripts/build-local-native-jit-sdk");
const { verifyStaticArtifacts, verifyStaticSdkRecipe, verifyStaticDependencies } =
  require("../scripts/native-linux-jit");
const { linuxStaticSdkRecipe } = require("../scripts/build-native-dpcpp-sdk");
const { buildFileInputs } = require("../scripts/build-source-inputs");

/** @param {import("node:test").TestContext} t */
function fixture(t) { return localFixture(t, localJitSdkContextFromWorkspace); }

/** @param {string} file */
function writeFile(file) { fs.writeFileSync(file, "fixture\n"); }

/** @param {string} output @param {string} phase */
function addPhase(output, phase) {
  writeFile(path.join(output, phase === "configure" ? "stage-configure.json" : "stage-" + phase + ".json"));
  writeFile(path.join(output, phase + ".log"));
  if (phase !== "configure") { writeFile(path.join(output, "dependencies-" + phase + ".log")); }
}

/** @param {string} output */
function addConfiguredTree(output) {
  fs.mkdirSync(output); fs.mkdirSync(path.join(output, "build"));
  writeFile(path.join(output, "before.json")); writeFile(path.join(output, "configured-tools.json"));
  writeFile(path.join(output, "commands.log")); writeFile(path.join(output, "commands.stderr.log"));
  addPhase(output, "configure");
}

/** @param {string} root */
function fakeTools(root) {
  return { ...compilerTools(root), systemdRun: path.join(root, "tools/systemd-run") };
}

test.describe("Local Linux JIT SDK build and admission", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("uses stable workspace outputs and accepts only exact prior-stage path results", t => {
    const f = fixture(t), selected = localJitSdkContext(f.context), paths = localJitSdkPaths(f.workspace);
    assert.deepEqual(selected.paths, paths);
    assert.deepEqual(localJitSdkPaths(f.workspace), paths, "local state has no per-run generation");
    assert.equal(paths.configFile, path.join(f.workspace, "compiler-sdk.json"));
    assert.equal(paths.staticComponent, paths.staticOutput + ".component");

    const tools = fakeTools(f.root), config = localJitSdkConfig(selected, tools, 2);
    assert.deepEqual(config, { version: 1, target: "linux", sources: path.join(f.workspace, "compiler-sources/sources.json"),
      sdk: path.join(f.workspace, "dpcpp-cuda-inputs/dpcpp"), resources: path.join(f.workspace, "linux-jit-resources/resources"),
      tools: { cmake: tools.cmake, ninja: tools.ninja, cc: tools.cc, cxx: tools.cxx }, jobs: 2 });
    assert.throws(() => localJitSdkContext({ ...f.context, inputs: { ...f.context.inputs, dpcppRoot: path.join(f.root, "other") }}),
      /exact admitted workspace paths/);
    assert.throws(() => localJitSdkContext({ ...f.context, resources: { ...f.context.resources, target: "x86_64-w64-windows-gnu" }}),
      /exact admitted workspace paths/);
  });

  test("recognizes only a contiguous public-producer phase prefix and preserves interrupted evidence", t => {
    const f = fixture(t), output = localJitSdkPaths(f.workspace).output;
    addConfiguredTree(output);
    assert.equal(localJitSdkPhasePrefix(output), "configure");
    addPhase(output, "support");
    assert.equal(localJitSdkPhasePrefix(output), "support");

    const gap = path.join(f.workspace, "phase-gap"); addConfiguredTree(gap); addPhase(gap, "targets");
    assert.throws(() => localJitSdkPhasePrefix(gap), /contiguous prefix/);
    assert.equal(fs.readFileSync(path.join(gap, "stage-targets.json"), "utf8"), "fixture\n");

    const interrupted = path.join(f.workspace, "phase-interrupted"); addConfiguredTree(interrupted);
    writeFile(path.join(interrupted, "support.log"));
    assert.throws(() => localJitSdkPhasePrefix(interrupted), /interrupted logs/);
    assert.equal(fs.readFileSync(path.join(interrupted, "support.log"), "utf8"), "fixture\n");

    const premature = path.join(f.workspace, "phase-premature-result"); addConfiguredTree(premature);
    writeFile(path.join(premature, "result.json"));
    assert.throws(() => localJitSdkPhasePrefix(premature), /before the final link/);
  });

  test("static SDK audit requires every proof once at the exact build path", t => {
    const { root } = fixture(t), names = [ "native-dpcpp-core", "native-static-adapter-selection",
      "native-umf-static", "native-level-zero-driver", "native-opencl-binding-static",
      "native-opencl-binding-dynamic", "native-opencl-driver" ];
    const rows = names.map(name => {
      const executable = path.join(root, name);
      fs.writeFileSync(executable, name);
      return { executable, bytes: name.length, sha256: buildFileInputs([ executable ])[executable] };
    });
    verifyStaticArtifacts(rows, root);
    for (const invalid of [ null, rows.slice(1), [ ...rows, rows[0] ], [ rows[1], ...rows.slice(1) ],
      [ null, ...rows.slice(1) ], [{ ...rows[0], executable: root }, ...rows.slice(1) ]]) {
      assert.throws(() => verifyStaticArtifacts(invalid, root), /audit artifacts/);
    }
  });

  test("static SDK warm admission detects edits against the public producer's current recipe", () => {
    const current = linuxStaticSdkRecipe();
    assert.doesNotThrow(() => verifyStaticSdkRecipe(current));
    const graph = { ...current.graph }, [ first ] = Object.keys(graph);
    assert.ok(first);
    graph[first || ""] = "0".repeat(64);
    assert.throws(() => verifyStaticSdkRecipe({ ...current, graph }), /source inputs are stale/);
  });

  test("static SDK dependency admission uses the producer path-hash map and rehashes current headers", t => {
    const f = fixture(t), header = path.join(f.root, "include", "synthetic.h");
    fs.mkdirSync(path.dirname(header)); writeFile(header);
    const dependencies = buildFileInputs([ header ]);
    assert.deepEqual(verifyStaticDependencies(dependencies), dependencies);
    assert.throws(() => verifyStaticDependencies([ header ]), /file-hash map/);
    fs.writeFileSync(header, "changed header\n");
    assert.throws(() => verifyStaticDependencies(dependencies), /inputs changed after production/);
  });

  for (const enclosed of [ false, true ]) {
    test(enclosed ? "forwards an enclosing-scope marker to the shared invoker and keeps both children in that scope" :
      "runs the public local slice only through the bounded systemd scope", t => {
      const f = fixture(t), tools = fakeTools(f.root),
        launch = scopedLaunch(t, enclosed, tools.systemdRun, "Local Linux JIT SDK build-only slice",
          "build-local-native-jit-sdk.js", [ "--local-jit-sdk", f.workspace, tools.cmake, tools.ninja,
            tools.cc, tools.cxx ]),
        result = buildLocalLinuxJitSdk(f.context, { tools, run: launch.run, environment: launch.environment });
      launch.verify();
      assert.deepEqual(result.reused, { compilerSdk: false, compilerIsolation: false, staticDpcppSdk: false,
        staticComponent: false });
      assert.equal(fs.existsSync(localJitSdkPaths(f.workspace).configFile), false,
        "the wrapper did not write outside its bounded child");
      assert.equal(fs.existsSync(localJitSdkPaths(f.workspace).output), false);
    });
  }
  test("a warm compiler config keeps its recorded job count while other config edits are rejected", t => {
    const f = fixture(t), tools = fakeTools(f.root), paths = localJitSdkPaths(f.workspace),
      recorded = localJitSdkConfig(localJitSdkContext(f.context), tools, 3);
    fs.writeFileSync(paths.configFile, JSON.stringify(recorded, null, 2) + "\n", { mode: 0o600 });
    /** @type {string[]} */ const labels = [];
    const dependencies = { verifyScope() { return undefined; }, auditInputs() { return undefined; },
      /** @type {typeof import("../scripts/build-local-native-sdk").runCommand} */
      run(_command, _args, options) {
        assert.ok(!Object.hasOwn(options, "timeout"));
        labels.push(options.label); throw new Error("stop after admission");
      } };
    assert.throws(() => runLocalJitSdkChild(f.context, tools, dependencies), /stop after admission/);
    assert.deepEqual(labels, [ "Local JIT SDK configure" ]);
    assert.deepEqual(JSON.parse(fs.readFileSync(paths.configFile, "utf8")), recorded, "recorded parallelism is not rewritten");
    fs.writeFileSync(paths.configFile, JSON.stringify({ ...recorded, tools: { ...recorded.tools, cc: tools.cxx }}, null, 2) + "\n");
    assert.throws(() => runLocalJitSdkChild(f.context, tools, dependencies), /Local JIT SDK config changed/);
    assert.deepEqual(labels, [ "Local JIT SDK configure" ]);
  });

  test("the heavy internal entry rejects a missing scope before auditing or writing", t => {
    const f = fixture(t), tools = fakeTools(f.root); let audited = false, ran = false;
    assert.throws(() => runLocalJitSdkChild(f.context, tools, {
      verifyScope() { throw new Error("cgroup limit missing"); },
      auditInputs() { audited = true; },
      run() { ran = true; throw new Error("producer must not start"); },
    }), /cgroup limit missing/);
    assert.equal(audited, false); assert.equal(ran, false);
    const paths = localJitSdkPaths(f.workspace);
    for (const file of [ paths.configFile, paths.output, paths.isolation, paths.staticOutput, paths.staticComponent ]) {
      assert.equal(fs.existsSync(file), false, file);
    }
  });
});
