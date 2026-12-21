"use strict";

const { describe, test } = require("node:test"), assert = require("node:assert/strict"),
  fs = require("node:fs"), path = require("node:path");
const {
  workspaceFixture, toolsFixture, hostSdk, llvmSdk, jitResources, coordinator, localBuildId, write, save,
} = require("./common/local-native-windows");
const jitStages = require("../scripts/native-jit-stages"),
  jitProducer = require("../scripts/build-native-jit-sdk"),
  isolationTools = require("../scripts/isolate-native-windows-jit"),
  { fileHash, buildFileInputs, readBuildJson } = require("../scripts/build-source-inputs"),
  {
    localWindowsJitSdkPaths, localWindowsJitCompilerConfig,
    expectedIsolationHandoff, buildLocalNativeWindowsJitSdk: buildLocal,
  } = require("../scripts/build-local-native-windows-jit-sdk");

/** @param {import("node:test").TestContext} t */
function fixture(t) {
  const { base, workspace, support } = workspaceFixture(t, "jit-sdk"), paths = localWindowsJitSdkPaths(workspace),
    tools = toolsFixture(base), { calls, record, dependencies: defaults } = coordinator(tools),
    manifestTools = {
      llvmAr: path.join(base, "llvm-ar"), llvmNm: path.join(base, "llvm-nm"),
      llvmObjcopy: path.join(base, "llvm-objcopy"),
    },
    windowsLlvm = llvmSdk(workspace, "1", "2"), windowsHostSdk = hostSdk(workspace, "4", "5", "6", "7"),
    windowsJitResources = jitResources(workspace, "8", "9", "a", "b"),
    resources = windowsJitResources.resources.root,
    sdk = path.join(support.dpcppCudaRoot, "dpcpp"),
    nativeTools = path.join(support.linuxJitResources, "bootstrap/build/bin");
  for (const dir of [ support.compilerSources, sdk, resources ]) { fs.mkdirSync(dir, { recursive: true }); }
  /** @param {string} file @param {string} [text] */
  const put = (file, text = path.basename(file)) => write(file, text, 0o700);
  for (const file of [ ...Object.values(tools), ...Object.values(manifestTools) ]) { put(file); }
  const clangTableGen = put(path.join(nativeTools, "clang-tblgen")),
    llvmTableGen = put(path.join(nativeTools, "llvm-tblgen")),
    descriptorFile = put(windowsLlvm.descriptor, "{}\n"),
    hermes = { root: put(support.hermesSdk), localBuildId, handoffSha256: "3".repeat(64) },
    input = { workspace, tools, hermes, windowsHostSdk, windowsLlvm, windowsJitResources };
  const context = { workspace, support, paths, windowsLlvm, windowsResources: windowsJitResources, windowsHostSdk, hermes,
    descriptor: {}, descriptorFile, hostCompiler: tools.cc, hostCompilers: { cc: tools.cc, cxx: tools.cc }, sdk, nativeTools,
    sources: path.join(support.compilerSources, "sources.json"), resources, isolationTools: manifestTools,
    toolManifest: { version: 1, tools: manifestTools }, tools };
  let admissionCount = 0;
  /** @satisfies {NonNullable<Parameters<typeof buildLocal>[1]>} */
  const dependencies = {
    ...defaults,
    admitInputs() { record("admit", ++admissionCount); return context; },
    prepareToolchain(_descriptor, _sdk, _nativeTools, output) {
      record("prepare", output);
      const toolchain = write(path.join(output, "toolchain.cmake"), "fixture toolchain\n");
      const result = { version: 1, toolchain, inputs: { [toolchain]: fileHash(toolchain) }, buildOnly: true,
        compiled: false, executed: false, publicationQualified: false };
      save(path.join(output, "result.json"), result);
      return result;
    },
    verifyToolchain(_descriptor, _sdk, _nativeTools, output) {
      return readBuildJson(path.join(output, "result.json"));
    },
    async buildPhase(/** @type {any} */ config, output, _environment, phase) {
      record("phase", phase, config.jobs);
      if (phase === "configure") {
        fs.mkdirSync(output); fs.mkdirSync(path.join(output, "build"));
        save(path.join(output, "before.json"), { config });
        for (const name of [
          "configured-tools.json", "commands.log", "commands.stderr.log", "stage-configure.json", "configure.log",
        ]) {
          fs.writeFileSync(path.join(output, name), "fixture\n");
        }
        return;
      }
      for (const name of [ "stage-" + phase + ".json", phase + ".log", "dependencies-" + phase + ".log" ]) {
        fs.writeFileSync(path.join(output, name), "fixture\n");
      }
      if (phase === "link") {
        put(path.join(output, "build", "sycl-jit.lib"), "original archive fixture\n");
        fs.writeFileSync(path.join(output, "result.json"), "{\"fixture\":true}\n");
      }
    },
    /** @returns {any} */
    inspect(output, expectedSha, toolsFile) {
      record("inspect", output, expectedSha);
      assert.equal(expectedSha, fileHash(path.join(output, "result.json")));
      const archive = path.join(output, "build", "sycl-jit.lib"), resultPath = path.join(output, "result.json"),
        commands = path.join(output, "commands.log"), toolMap = readBuildJson(toolsFile).tools, hashes = isolationTools.hashTools(toolMap),
        evidence = { "commands.log": { path: commands, sha256: fileHash(commands) }};
      return { sdkRoot: output, resultPath, resultSha256: expectedSha, result: { proof: { path: path.join(output, "build", "proof.exe"), sha256: "d".repeat(64) },
        libraries: [{ path: archive, sha256: fileHash(archive) }], recipe: jitProducer.jitSdkRecipe() },
      evidence, archives: [ archive ], linkLine: "fixture link", linkLineSha256: "1".repeat(64), recipeSha256: "2".repeat(64),
      inputHashes: buildFileInputs([ tools.cmake ]), tools: toolMap, toolsManifestSha256: fileHash(toolsFile), toolHashes: hashes,
      protectedPaths: [ output, archive, toolsFile, ...Object.values(toolMap) ]};
    },
    runIsolation(prior, _toolsFile, output) {
      record("isolate", output); fs.mkdirSync(output);
      const archive = put(
        path.join(output, path.basename(prior.archives[0] || "archive.lib")), "isolated archive fixture\n",
      );
      const map = write(path.join(output, "rename.map"), "old new\n");
      const sourceHashes = Object.fromEntries([ "native-coff-archive.js", "native-compiler-isolation.js", "build-source-inputs.js" ]
        .map(name => { const file = require.resolve("../scripts/" + name); return [ file, fileHash(file) ]; }));
      const transformed = [{ input: prior.archives[0], inputSha256: prior.result.libraries[0]?.sha256, output: archive,
          sha256: fileHash(archive), rewrittenMembers: 0, members: 1, checkedMemberSha256: "3".repeat(64) }],
        result = { version: 1, prefix: "mom_dpcpp23_", entryPoints: require("../scripts/native-compiler-isolation").dpcppEntries,
          symbols: 1, map, mapSha256: fileHash(map), transformed,
          toolHashes: Object.fromEntries(Object.values(prior.tools).map(file => [ file, fileHash(file) ])),
          sourceHashes,
          checks: { memberOrderPreserved: true, nonDirectivePayloadsPreserved: true, mappedDirectivesPreserved: true,
            symbolOrderPreserved: true, auxiliaryRecordsPreserved: true, relocationsPreserved: true },
          buildOnly: true, executed: false, publicationQualified: false };
      save(path.join(output, "result.json"), result);
      const labels = [ "tool-0", "tool-1", "tool-2", "definitions-0", "isolate-0" ];
      for (const label of labels) { fs.writeFileSync(path.join(output, label + ".command.json"), "{}\n"); fs.writeFileSync(path.join(output, label + ".log"), "fixture\n"); }
      save(path.join(output, "handoff.json"), expectedIsolationHandoff(paths, prior, result));
    },
  };
  return {
    paths, support, tools, input, context, calls, dependencies, clangTableGen, llvmTableGen,
    get admissions() { return admissionCount; },
  };
}

describe("Local Windows JIT SDK coordinator", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("guards the memory scope before inspecting inputs", async () => {
    const calls = /** @type {string[]} */ ([]);
    await assert.rejects(buildLocal(null, {
      verifyScope() { calls.push("scope"); },
      resolveTools() { calls.push("tools"); return /** @type {any} */ ({}); },
    }), /marked workspace/);
    assert.deepEqual(calls, [ "scope" ]);
  });

  test("uses the public Windows target config, every maintained phase, and warm-readmits without restamping", async t => {
    const f = fixture(t), first = await buildLocal(f.input, f.dependencies), before = f.calls.length,
      config = readBuildJson(f.paths.config), second = await buildLocal(f.input, f.dependencies);
    assert.equal(config.target, "windows"); assert.equal(config.jobs, 2);
    assert.equal(config.sdk, f.context.sdk); assert.equal(config.resources, f.context.resources);
    assert.equal(config.tools.toolchain, path.join(f.paths.toolchain, "toolchain.cmake"));
    assert.deepEqual(f.calls.filter(call => call.name === "phase").map(call => call.args[0]), [ "configure", ...jitStages.jitBuildStages ]);
    assert.deepEqual(f.calls.slice(before).filter(call => [ "phase", "prepare", "isolate" ].includes(call.name)), []);
    assert.equal(first.reused, false); assert.equal(second.reused, true); assert.equal(first.compilerResultSha256, second.compilerResultSha256);
    assert.equal(fs.existsSync(path.join(f.paths.output, "result.json")), true);
    assert.equal(Object.hasOwn(second, "runAttempt"), false);
    assert.deepEqual(fs.readdirSync(f.paths.root).sort(), [ "config.json", "descriptor.json", "compiler-sdk", "isolation", "llvm-tools.json", "provenance.json", "toolchain" ].sort());
  });

  test("warm admission keeps the job count recorded by an earlier MOM_BUILD_JOBS selection", async t => {
    const f = fixture(t);
    await buildLocal(f.input, { ...f.dependencies, environment: { MOM_BUILD_JOBS: "3" }});
    const before = f.calls.length, second = await buildLocal(f.input, { ...f.dependencies, environment: { MOM_BUILD_JOBS: "5" }});
    assert.equal(readBuildJson(f.paths.config).jobs, 3, "the recorded config is not rewritten");
    assert.equal(second.reused, true); assert.equal(second.jobs, 5);
    assert.deepEqual(f.calls.slice(before).filter(call => [ "phase", "prepare", "isolate" ].includes(call.name)), []);
  });

  test("preserves unknown, partial, changed-input, and stale-result state", async t => {
    const f = fixture(t); await buildLocal(f.input, f.dependencies);
    fs.writeFileSync(path.join(f.paths.root, "unknown"), "keep\n");
    await assert.rejects(buildLocal(f.input, f.dependencies), /contains unknown entries/);
    assert.equal(fs.readFileSync(path.join(f.paths.root, "unknown"), "utf8"), "keep\n");

    const partial = fixture(t), stop = { ...partial.dependencies, async buildPhase() { throw new Error("fixture interruption"); } };
    await assert.rejects(buildLocal(partial.input, stop), /fixture interruption/);
    const partialContents = fs.readdirSync(partial.paths.root).sort();
    await assert.rejects(buildLocal(partial.input, partial.dependencies), /incomplete or contains unknown entries/);
    assert.deepEqual(fs.readdirSync(partial.paths.root).sort(), partialContents);

    const stale = fixture(t), built = await buildLocal(stale.input, stale.dependencies), resultFile = path.join(built.compilerSdk, "result.json");
    fs.appendFileSync(resultFile, "stale\n");
    await assert.rejects(buildLocal(stale.input, stale.dependencies), /changed after its local handoff/);
    assert.equal(fs.readFileSync(resultFile, "utf8").endsWith("stale\n"), true);

    const drift = fixture(t), { admitInputs } = drift.dependencies;
    drift.dependencies.admitInputs = () => {
      const context = admitInputs(), { windowsResources } = context;
      if (drift.admissions === 1) { return context; }
      return { ...context, windowsResources: { ...windowsResources,
        resources: { ...windowsResources.resources, manifestSha256: "c".repeat(64) }}};
    };
    const drifted = await buildLocal(drift.input, drift.dependencies).catch(error => error);
    assert.match(drifted.message, /inputs changed during production/);
    assert.equal(fs.existsSync(path.join(drift.paths.root, "compiler-sdk", "result.json")), true);
  });

  test("rejects malformed target config and changed toolchain inputs", t => {
    const f = fixture(t), config = /** @type {any} */ ({ version: 1, target: "linux", sources: path.join(f.support.compilerSources, "sources.json"),
      sdk: f.context.sdk, resources: f.context.resources, tools: { cmake: f.tools.cmake, ninja: f.tools.ninja, toolchain: path.join(f.paths.toolchain, "toolchain.cmake") },
      inputs: [ path.join(f.paths.toolchain, "toolchain.cmake") ], jobs: 2 });
    assert.throws(() => localWindowsJitCompilerConfig(f.support, config), /config differs/);
    assert.notEqual(fileHash(f.clangTableGen), fileHash(f.llvmTableGen));
  });
});
