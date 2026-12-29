"use strict";

const childProcess = require("node:child_process");
const {
  test, assert, fs, path, repo, artifactsFor, assertFields, assertMatches, assertProperties, assertRows,
  assertTamperedFiles, assertThrowsEach, buildCpp, checkBuildGate, compileFlags, directoryTest, discover: findTool,
  expectRun, fileHashes, fixtureTest, fixtureTests, linkFlags, makeHeaderPack, mkdir, mockEnv, native, patchSource,
  plainDirectoryTest, plainTempDir, read, readJson, run, sha256, sourceTests, suiteFixture, tempDir, testCases,
  testRejections, testValue, unavailable, withEnv, withSymlinkSwap, writeFile, writeJson,
} = require("./common/host-test");
const { fileHash } = require("../scripts/build-source-inputs");
const { isolateCoffObjects, rewriteCoffDirectives, coffSectionPayloads } = require("../scripts/native-compiler-isolation");
const { driverImports, driverSignatures, forwardingSource } = require("../scripts/native-cuda-adapter");
const { cudaSdkInput, adapterInputs, openclInputs, pins } = require("../scripts/native-dpcpp-pins");
const { isolateLevelZeroAdapter } = require("../scripts/native-level-zero-adapter");
const gpuConfig = require("../scripts/run-native-windows-gpu-ci");
const { validateWindowsGpuConfig } = require("../scripts/build-native-windows-gpu");
const cudaImages = require("../scripts/native-cuda-images");
const windowsHostSdkReader = require("../scripts/native-windows-application");
const linuxLlvmToolReader = require("../scripts/native-linux-llvm-tools");
const rocmHipHeaders = require("../scripts/native-rocm-hip-headers");
const preparedSdkSources = require("../scripts/prepare-native-sdk-sources");
const ciTar = require("../scripts/native-ci-job");
const dpcppInputs = require("../scripts/native-dpcpp-cuda-inputs");
const { syclRevision } = require("../scripts/native-sycl-inputs");
const { windowsSdkIncludeRoots: sdkRoots, windowsSdkOverlayFixture } = require("./common/local-native-windows");

const discover = (name) => findTool(name, { allowBare: true });
const clang = discover("clang-cl") || discover("clang"), lldLink = discover("lld-link");
const tools = { llvmObjcopy: discover("llvm-objcopy"), llvmReadobj: discover("llvm-readobj"), llvmNm: discover("llvm-nm") };
const toolchainSkip = clang && lldLink && Object.values(tools).every(Boolean) ? false : unavailable;
const patch = read("runtime/dpcpp-static-adapters.patch");
const cmake = read("tests/native/dpcpp-static/CMakeLists.txt");
const staticProof = read("tests/reference/native-dpcpp-static.cpp");

function compile(directory, name, contents, output = name) {
  const source = writeFile(path.join(directory, name + ".cpp"), contents, { flag: "wx" }), object = path.join(directory, output + ".obj");
  run(clang, [ ...compileFlags, source, "-o", object ], directory);
  return object;
}

function fixture(t, directives = false) {
  const directory = tempDir(t, "mom-coff-isolation-");
  const source = (value, factory) => [
    ...(directives ? [ '#pragma comment(linker, "/INCLUDE:sharedHelper")' ] : []),
    "using Size = decltype(sizeof(0)); struct ImageCandidates { int selected; };",
    `extern "C" __declspec(selectany) int sharedData = ${value};`,
    'extern "C" void mom_cuda_images_select_embedded(const char*, Size, int, ImageCandidates*) noexcept;',
    `extern "C" ${directives ? "__declspec(dllexport) " : ""}__declspec(noinline) inline int sharedHelper() { volatile int local[4] = {sharedData, 1, 2, 3}; return local[0]; }`,
    `extern "C" __declspec(noinline) int ${factory}() { ImageCandidates c{}; mom_cuda_images_select_embedded(nullptr, 0, 80, &c); volatile int v = sharedHelper() + c.selected; __try { return v; } __except(1) { return -1; } }`,
  ].join("\n") + "\n";
  const objects = [ compile(directory, "profile-one", source(7, "factory1"), "profile-1"), compile(directory, "profile-two", source(11, "factory2"), "profile-2") ];
  const entry = compile(directory, "entry", [
    "using Size = decltype(sizeof(0)); struct ImageCandidates { int selected; };",
    'extern "C" int factory1(); extern "C" int factory2();',
    'extern "C" void mom_cuda_images_select_embedded(const char*, Size, int, ImageCandidates* out) noexcept { if (out) out->selected = 1; }',
    'extern "C" int mainCRTStartup() { return factory1() + factory2(); }', "",
  ].join("\n"));
  const isolate = (output, prefix, toolOverrides) => isolateCoffObjects({
    tools: { ...tools, ...toolOverrides }, objects, output, prefix, entryPoints: [ "factory1", "factory2" ],
  });
  const receipt = isolate(path.join(directory, "isolated"), "mom_coff_"), proof = path.join(directory, "proof.exe");
  run(lldLink, [ ...linkFlags, "/out:" + proof, ...receipt.outputs.map((o) => o.path), entry ], directory);
  return { directory, objects, entry, receipt, proof, tools, isolate };
}

const objectTest = fixtureTests({}, fixture);

test.describe("Maintained Windows COFF graph isolation", { skip: toolchainSkip }, () => {
  const probe = fixtureTests({ skip: process.platform !== "linux" }, fixture);
  const writeTool = (dir, name, source, shebang = process.execPath) =>
    writeFile(path.join(dir, name), `#!${shebang}\n${source}\n`, { flag: "wx", mode: 0o755 });

  probe("captures each original LLVM inspection once without repeating the bounded diagnostic", (selected) => {
    const calls = path.join(selected.directory, "readobj-calls.jsonl");
    const wrapper = writeTool(selected.directory, "counting-readobj",
      'const fs=require("node:fs"),cp=require("node:child_process"),args=process.argv.slice(2);' +
      `fs.appendFileSync(${JSON.stringify(calls)},JSON.stringify(args)+"\\n");` +
      `const r=cp.spawnSync(${JSON.stringify(selected.tools.llvmReadobj)},args,{stdio:"inherit"});process.exit(r.status??1);`);
    const receipt = selected.isolate(path.join(selected.directory, "single-inspection"), "mom_single_", { llvmReadobj: wrapper });
    const invocations = fs.readFileSync(calls, "utf8").trim().split("\n").map((line) => JSON.parse(line));
    assertRows(selected.objects, (obj) => assert.equal(invocations.filter((args) => args.at(-1) === obj).length, 1));
    for (const [ index, input ] of receipt.inputs.entries()) {
      assert.match(fs.readFileSync(path.join(receipt.output, `input-${index}-readobj.log`), "utf8"), /Format: COFF-x86-64/);
      assert.equal(input.sha256, fileHash(input.path));
    }
  });

  objectTest("keeps compact payload/metadata digests, full LLVM evidence, and literal provenance", (selected) => {
    const { receipt } = selected, result = readJson(path.join(receipt.output, "result.json"));
    assert.equal(result.kind, "windows-coff-graph-isolation");
    for (const [ key, file ] of Object.entries(tools)) { assert.equal(result.tools[key].path, file); }
    assertProperties(result.map, { path: receipt.map.path, sha256: fileHash(receipt.map.path) });
    assert.deepEqual(result.inputs.map((i) => i.path), selected.objects);
    assert.deepEqual(result.outputs.map((o) => o.path), receipt.outputs.map((o) => o.path));
    for (const [ index, output ] of receipt.outputs.entries()) {
      assert.ok(!Object.hasOwn(output, "metadata") && !Object.hasOwn(output, "payloads"));
      assert.match(output.metadataSha256, /^[0-9a-f]{64}$/);
      assertFields(output, {
        payloadSha256: sha256(JSON.stringify(coffSectionPayloads(output.path))),
        nonDirectivePayloadSha256: receipt.inputs[index]?.nonDirectivePayloadSha256,
        nonDirectiveMetadataSha256: receipt.inputs[index]?.nonDirectiveMetadataSha256,
      });
      assert.equal(result.outputs[index].payloadSha256, result.inputs[index].payloadSha256);
      assert.match(fs.readFileSync(path.join(receipt.output, `output-${index}-readobj.log`), "utf8"), /Symbols \[/);
    }
  });

  test("rewrites compiler-generated linker roots, exports, quoted aliases, and alternates safely", (t) => {
    const selected = fixture(t, true);
    assertProperties(selected.receipt.checks, { nonDirectivePayloadsPreserved: true, sectionPayloadsPreserved: false });
    for (const output of selected.receipt.outputs) {
      assert.ok(output.directives.rewritten >= 2);
      const text = run(selected.tools.llvmReadobj, [ "--coff-directives", output.path ], selected.directory);
      assertMatches(text, [ /\/include:"?mom_coff_sharedHelper/i, /\/export:"?mom_coff_sharedHelper/i ]);
      assert.doesNotMatch(text, /\/(?:include|export):"?sharedHelper(?:"|\s|$)/i);
    }
    const names = new Map([[ "?helper@@", "mom_private_?helper@@" ], [ "fallback", "mom_private_fallback" ]]);
    const src = '/DEFAULTLIB:"C:\\SDK with space\\libcmt.lib" /FAILIFMISMATCH:"RuntimeLibrary=MT_StaticRelease" /EXPORT:"alias=?helper@@,DATA" /ALTERNATENAME:external=fallback /INCLUDE:"?helper@@"\0';
    const result = rewriteCoffDirectives(src, names);
    assert.equal(result.rewritten, 3);
    assert.equal(result.text, src.replace("alias=?helper@@", "alias=mom_private_?helper@@")
      .replace("external=fallback", "external=mom_private_fallback").replace('/INCLUDE:"?helper@@"', '/INCLUDE:"mom_private_?helper@@"'));
    assert.throws(() => rewriteCoffDirectives("/ALTERNATENAME:missing_target", names), /Unsupported COFF symbol directive/);
  });

  plainDirectoryTest("preserves external fallback alias chains and rejects conflicting fallback bindings", "mom-coff-alias-", (directory) => {
    const outputs = [], receipts = [];
    for (const index of [ 1, 2 ]) {
      const object = compile(directory, `profile-${index}`, [
        '#pragma comment(linker, "/alternatename:featureAlias=feature")',
        '#pragma comment(linker, "/alternatename:feature=weakFeature")',
        'extern "C" __declspec(selectany) int weakFeature = 0;',
        `extern "C" __declspec(selectany) int privateData = ${index};`,
        `extern "C" int featureAlias; extern "C" int factory${index}() { return featureAlias + privateData; }`,
      ].join("\n") + "\n");
      const receipt = isolateCoffObjects({
        tools, objects: [ object ], output: path.join(directory, "isolated-" + index),
        prefix: `mom_profile${index}_`, entryPoints: [ "factory" + index ],
      });
      receipts.push(receipt); outputs.push(...receipt.outputs.map((row) => row.path));
    }
    const entry = compile(directory, "entry", [
      '#pragma comment(linker, "/alternatename:feature=weakFeature")',
      'extern "C" __declspec(selectany) int weakFeature = 0; extern "C" int feature = 3;',
      'extern "C" int factory1(); extern "C" int factory2(); extern "C" int mainCRTStartup() { return factory1() + factory2(); }',
    ].join("\n") + "\n");
    run(lldLink, [ ...linkFlags, "/out:" + path.join(directory, "proof.exe"), ...outputs, entry ], directory);
    for (const receipt of receipts) {
      assertFields(receipt, { sharedFallbackSymbols: [ "feature", "featureAlias", "weakFeature" ]});
      assert.deepEqual(receipt.map.entries.map((row) => row.from), [ "privateData" ]);
      assert.equal(receipt.checks.nonDirectivePayloadsPreserved, true);
    }
    const conflictOut = path.join(directory, "conflict-out");
    const conflict = compile(directory, "conflict", '#pragma comment(linker, "/alternatename:feature=first")\n#pragma comment(linker, "/alternatename:feature=second")\nextern "C" int factory() { return 1; }\n');
    assert.throws(() => isolateCoffObjects({ tools, objects: [ conflict ], output: conflictOut, prefix: "mom_conflict_", entryPoints: [ "factory" ]}), /Conflicting COFF fallback aliases/);
    assert.equal(fs.existsSync(conflictOut), false);
  });

  objectTest("renames duplicate definitions while preserving COMDAT, associative xdata, and zero-init BSS", (selected) => {
    const { receipt } = selected;
    assert.deepEqual(receipt.entryPoints, [ "factory1", "factory2" ]);
    assert.deepEqual(receipt.map.entries.map((e) => e.from).sort(), [ "sharedData", "sharedHelper" ]);
    assertFields(receipt.checks, {
      oldCollisionDefinitions: 0, oldCollisionReferences: 0, sectionMetadataPreserved: true, sectionPayloadsPreserved: true,
      comdatSelectionPreserved: true, associativeXdataPreserved: true, externalUndefinedImportsPreserved: true,
    });
    assert.deepEqual(receipt.inputs.map((input) => input.sha256), selected.objects.map(fileHash));
    for (const [ index, output ] of receipt.outputs.entries()) {
      assert.equal(output.sha256, fileHash(output.path));
      const definitions = run(selected.tools.llvmNm, [ "-P", "-g", "--defined-only", output.path ], selected.directory);
      assert.match(definitions, /^mom_coff_shared(?:Data|Helper)\s/m);
      assert.ok(definitions.split(/\r?\n/).some((line) => line.startsWith(`factory${index + 1} `)));
      assert.doesNotMatch(definitions, /^shared(?:Data|Helper)\s/m);
      assert.match(run(selected.tools.llvmNm, [ "-P", "--undefined-only", output.path ], selected.directory), /^mom_cuda_images_select_embedded\s/m);
      assert.equal(readJson(path.join(receipt.output, `isolate-${index}.command.json`)).args[0], "--redefine-syms=" + receipt.map.path);
    }
    assert.match(run(selected.tools.llvmNm, [ "-P", "-g", "--defined-only", selected.entry ], selected.directory), /^mom_cuda_images_select_embedded\s/m);
    const pe = run(selected.tools.llvmReadobj, [ "--file-headers", "--coff-imports", selected.proof ], selected.directory);
    assert.match(pe, /^Format:\s+COFF-x86-64\s*$/m); assert.doesNotMatch(pe, /^Import \{/m);

    const zero = compile(selected.directory, "zero", 'extern "C" __declspec(selectany) int zeroData; extern "C" int bssFactory() { return zeroData; }\n');
    const zeroReceipt = isolateCoffObjects({ tools: selected.tools, objects: [ zero ], output: path.join(selected.directory, "zero-isolated"), prefix: "mom_zero_", entryPoints: [ "bssFactory" ]});
    assert.equal(zeroReceipt.checks.sectionPayloadsPreserved, true);
    assert.ok(coffSectionPayloads(zeroReceipt.outputs[0].path).some((s) => s.bytes === 4 && (s.characteristics & 0x80)));
    const ceilingSym = "k" + "x".repeat(4086);
    const ceiling = compile(selected.directory, "ceiling", `#pragma comment(linker, "/INCLUDE:${ceilingSym}")\n` +
      `extern "C" __declspec(noinline) int ${ceilingSym}() { return 7; }\n` +
      `extern "C" int ceilingFactory() { return ${ceilingSym}(); }\n`);
    const ceilingReceipt = isolateCoffObjects({ tools: selected.tools, objects: [ ceiling ], output: path.join(selected.directory, "ceiling-isolated"), prefix: "mom_acpp_cuda_gpu_", entryPoints: [ "ceilingFactory" ]});
    assert.equal(ceilingReceipt.map.entries[0]?.to.length, 4105);
  });

  objectTest("keeps independently isolated profiles distinct instead of collapsing selectany COMDATs", ({ directory, objects, entry }) => {
    for (const object of objects) { assertMatches(run(tools.llvmNm, [ "-P", "-g", "--defined-only", object ], directory), [ /^sharedData /m, /^sharedHelper /m ]); }
    const linkMap = (name, files) => {
      const base = path.join(directory, name);
      run(lldLink, [ ...linkFlags, "/out:" + base + ".exe", "/map:" + base + ".map", ...files, entry ], directory);
      return fs.readFileSync(base + ".map", "utf8");
    };
    const owners = objects.map((obj) => path.basename(obj));
    const collapsed = linkMap("unisolated", objects).split(/\r?\n/).filter((line) => /\s(sharedData|sharedHelper)\s/.test(line));
    const collapsedOwners = new Set(collapsed.map((line) => owners.find((owner) => line.trim().endsWith(owner))));
    assert.ok(collapsed.length === 2 && collapsedOwners.size >= 1 && !collapsedOwners.has(undefined));

    const outputs = objects.map((object, index) => {
      const number = index + 1, prefix = `mom_profile${number}_`;
      const profile = isolateCoffObjects({ tools, objects: [ object ], output: path.join(directory, `profile-${number}-isolated`), prefix, entryPoints: [ "factory" + number ]});
      assert.deepEqual(profile.map.entries.map((row) => row.from).sort(), [ "sharedData", "sharedHelper" ]);
      const relocations = run(tools.llvmReadobj, [ "--file-headers", "--sections", "--section-relocations", "--symbols", profile.outputs[0].path ], directory);
      assertRows([ "sharedHelper", "sharedData" ], (sym) => assert.ok(relocations.includes("IMAGE_REL_AMD64_REL32 " + prefix + sym), sym));
      assert.doesNotMatch(relocations, new RegExp(`mom_profile${3 - number}_shared(?:Data|Helper)`));
      return profile.outputs[0].path;
    });
    assertMatches(linkMap("profiles-isolated", outputs),
      [ /mom_profile1_sharedData/, /mom_profile1_sharedHelper/, /mom_profile2_sharedData/, /mom_profile2_sharedHelper/ ]);
  });

  objectTest("rejects malformed paths, options, and unknown COFF before creating output", ({ directory, tools: tSet, objects }) => {
    const output = path.join(directory, "invalid"), unknown = writeFile(path.join(directory, "unknown.obj"), "not a COFF object\n", { flag: "wx" });
    assertThrowsEach((changes) => {
      try { return isolateCoffObjects({ tools: tSet, objects, prefix: "mom_bad_", entryPoints: [ "factory1", "factory2" ], output, ...changes }); } finally {
        assert.equal(fs.existsSync(output), false);
      }
    }, [
      [{ prefix: "bad prefix" }, /private symbol prefix/ ], [{ extra: true }, /unsupported fields/ ],
      [{ objects: [ objects[0], objects[0] ]}, /distinct/ ],
      [{ objects: [ unknown, objects[1] ]}, /COFF input 0 readobj failed|unknown COFF|Unresolved COFF/ ],
      [{ tools: { ...tSet, llvmObjcopy: process.platform === "win32" ? process.execPath : "/bin/sh" }}, /not an LLVM tool|version failed/ ],
    ]);
  });

  probe("rejects altered host code, self-mutating tools, metadata caps, output symlinks, and incomplete inspection", (selected) => {
    const checkFault = (key, name, script, pattern, post = (out) => assert.equal(fs.existsSync(out), false), shebang) => {
      const tool = writeTool(selected.directory, name, script, shebang), out = path.join(selected.directory, name + "-out");
      assert.throws(() => selected.isolate(out, `mom_${name.replaceAll("-", "_")}_`, { [key]: tool }), pattern);
      post(out, tool);
    };
    checkFault("llvmObjcopy", "changing-objcopy",
      'const fs=require("fs"),cp=require("child_process"),args=process.argv.slice(2);' +
      `const r=cp.spawnSync(${JSON.stringify(selected.tools.llvmObjcopy)},args,{stdio:"inherit"});` +
      'if(r.status!==0||args[0]==="--version")process.exit(r.status??1);' +
      "const f=args.at(-1),b=fs.readFileSync(f);for(let i=0;i<b.readUInt16LE(2);i++){const s=20+i*40,n=b.readUInt32LE(s+16),p=b.readUInt32LE(s+20);if(n&&p){b[p]^=1;fs.writeFileSync(f,b);break;}}",
      /changed section payload bytes/, () => undefined);
    checkFault("llvmObjcopy", "self-mutating-objcopy",
      'const fs=require("fs");if(process.argv[2]==="--version"){fs.appendFileSync(__filename,"\\n");process.stdout.write("LLVM self-mutating objcopy\\n");}',
      /COFF tool changed during isolation/);
    checkFault("llvmNm", "noisy-nm",
      'const a=process.argv.slice(2);if(a[0]==="--version"){process.stdout.write("LLVM synthetic nm\\n");process.exit(0);}' +
      'if(a.includes("--defined-only")){let t="";for(let i=0;i<200001;i++)t+="s"+i.toString(36)+" T 0 0\\n";process.stdout.write(t);}',
      /COFF aggregate metadata budget exceeded/);
    checkFault("llvmObjcopy", "symlink-objcopy",
      'const fs=require("fs"),a=process.argv.slice(2);if(a[0]==="--version"){process.stdout.write("LLVM symlink objcopy\\n");process.exit(0);}fs.symlinkSync(a.at(-2),a.at(-1));',
      /COFF isolated output must not be a symlink/, (out) => assert.equal(fs.lstatSync(path.join(out, "object-0000.obj")).isSymbolicLink(), true));
    checkFault("llvmReadobj", "fake-readobj",
      'if [ "$1" = "--version" ]; then echo "fake LLVM readobj"; else printf "Format: COFF-x86-64\\nArch: x86_64\\nAddressSize: 64bit\\n"; fi',
      /Unresolved COFF section format/, undefined, "/bin/sh");
    checkFault("llvmObjcopy", "fake-objcopy",
      'if [ "$1" = "--version" ]; then echo "fake LLVM objcopy"; else echo "intentional objcopy failure" >&2; exit 17; fi',
      /COFF isolate-0 failed/, (out, tool) => {
        assert.match(fs.readFileSync(path.join(out, "isolate-0.log"), "utf8"), /intentional objcopy failure/);
        assert.equal(readJson(path.join(out, "isolate-0.command.json")).tool, tool);
      }, "/bin/sh");
  });
});

test.describe("Static DPC++ CUDA build admission and original graph", () => {
  test("CUDA stays disabled unless explicitly selected and never implicitly enables Level Zero or OpenCL", () => {
    const env = { MOM_AOT_DPCPP_CUDA_SDK: "/build/cuda" };
    assert.deepEqual([ cudaSdkInput({}), cudaSdkInput(env), adapterInputs(env), openclInputs(env),
      adapterInputs({ ...env, MOM_AOT_DPCPP_HWLOC_SOURCE: "/hwloc" }) ], [ null, "/build/cuda", null, null, null ]);
    assert.throws(() => adapterInputs({ MOM_AOT_DPCPP_HWLOC_SOURCE: "/hwloc" }), /explicitly/);
  });

  testRejections("unsafe SDK values cannot become CMake expressions or lists", (v) => cudaSdkInput({ MOM_AOT_DPCPP_CUDA_SDK: v }),
    [ "", "relative", "/sdk;other", "/sdk/$value", '/sdk/"quoted"', "/sdk/line\nbreak", "/sdk/back\\slash" ], /absolute CUDA SDK/);

  sourceTests(cmake, [[ "reuses the original adapter archive, transitive static dependencies, and static hwloc", [
    /\$<TARGET_FILE:ur_adapter_cuda>/, /get_target_property\(cuda_dependencies ur_adapter_cuda LINK_LIBRARIES\)/,
    /target_link_libraries\(mom-ur-cuda-static INTERFACE "\$\{cuda_object\}" \$\{cuda_dependencies\}\)/,
    /add_dependencies\(mom-ur-cuda-static mom-ur-cuda-isolation\)/,
    /if\(MOM_DPCPP_LEVEL_ZERO_SOURCE OR MOM_DPCPP_CUDA_SDK\)[\s\S]*set\(UMF_LINK_HWLOC_STATICALLY ON/,
    /FETCHCONTENT_SOURCE_DIR_HWLOC_TARG "\$\{MOM_DPCPP_HWLOC\}"/,
    ...[ "include/cuda.h", "include/nvml.h", "runtime/system-driver.h", "scripts/native-compiler-isolation.js",
      "scripts/native-audit.js", "scripts/build-source-inputs.js", "cuda-factory.cpp" ].map((s) => new RegExp(s.replaceAll(".", "\\."))),
  ]]]);

  test("Threads discovery precedes Unified Runtime and factory/no-driver/Engineering boundaries hold", () => {
    const parent = cmake.indexOf("find_package(Threads REQUIRED)");
    assert.ok(parent >= 0 && parent < cmake.indexOf('/unified-runtime" ur-runtime)'));
    const factory = read("tests/native/dpcpp-static/cuda-factory.cpp");
    assert.match(factory, /urAllAddrTable\(UR_API_VERSION_CURRENT, table\)/); assert.doesNotMatch(factory, /pfn\w+\s*=/);
    assertMatches(staticProof, [ /platform\.get_backend\(\) != sycl::backend::ext_oneapi_cuda \|\| !platform\.get_devices\(\)\.empty\(\)/, /cuda_count != 1/ ]);
    assertRows([ "scripts/dev.js", "scripts/build-release.js" ], (file) => assert.doesNotMatch(read(file), /native-cuda-adapter|native-dpcpp-pins/));
    const helper = read("scripts/native-cuda-adapter.js");
    assert.match(helper, /entryPoints: \[\s*"mom_ur_cuda_factory"\s*\]/); assert.doesNotMatch(helper, /nvidia-smi|\/dev\/nvidia|dlopen\(/);
  });

  sourceTests(patch, [
    [ "the normal shared adapter still links its unchanged driver targets",
      [ /\+else\(\)\n\+ {2}target_link_libraries\(\$\{TARGET_NAME\} PRIVATE cudadrv CUDA::nvml\)/, /\+ {2}set\(ADAPTER_LIB_TYPE STATIC\)/ ]],
    [ "the loader registers only the opaque private factory",
      [ /mom_ur_cuda_factory\(&cuda\.dditable\)/, /if \(result != UR_RESULT_SUCCESS\)\n\+ {8}return result/, /markAdapterAsStaticallyLoaded\("ur_adapter_cuda"\)/ ]],
  ]);
});

test.describe("Native CUDA adapter generated driver boundary", { skip: process.platform !== "linux" }, () => {
  const entries = [
    { name: "cuInit", count: 1 }, { name: "cuMemAlloc_v2", count: 2 }, { name: "cuCtxGetCurrent", count: 1 },
    { name: "cuGetErrorString", count: 2 }, { name: "nvmlInit_v2", count: 0 }, { name: "nvmlErrorString", count: 1 },
    { name: "nvmlDeviceGetFanSpeed", count: 2 },
  ];
  const files = suiteFixture("mom-cuda-forwarding-", (root) => {
    writeFile(path.join(root, "cuda.h"), "#pragma once\n#include <cstddef>\n#define CUDAAPI\n" +
      "enum CUresult {CUDA_SUCCESS,CUDA_ERROR_NOT_INITIALIZED,CUDA_ERROR_NO_DEVICE,CUDA_ERROR_INVALID_VALUE};\n" +
      'using CUdeviceptr=unsigned long long; using CUcontext=struct Context*;\nextern "C" {\n' +
      "CUresult cuInit(unsigned); CUresult cuMemAlloc_v2(CUdeviceptr*,size_t); CUresult cuCtxGetCurrent(CUcontext*); CUresult cuGetErrorString(CUresult,const char**);\n}\n");
    writeFile(path.join(root, "nvml.h"), "#pragma once\nenum nvmlReturn_t {NVML_SUCCESS,NVML_ERROR_UNINITIALIZED}; using nvmlDevice_t=struct NvmlDevice*;\n" +
      'extern "C" { nvmlReturn_t nvmlInit_v2(); const char* nvmlErrorString(nvmlReturn_t); nvmlReturn_t nvmlDeviceGetFanSpeed(nvmlDevice_t,unsigned*); }\n');
    writeFile(path.join(root, "driver-forwarding.cpp"), forwardingSource(entries));
    return buildCpp(path.join(root, "forward"), [ "-pthread", "-I", root, "-I", path.join(__dirname, "../runtime"), native("cuda-driver-forwarding.cpp") ]);
  });

  for (const [ mode, label ] of [[ "0", "available driver" ], [ "1", "absent drivers" ], [ "2", "missing optional symbol" ]]) {
    test(`${label}: exact ABI, typed arguments, cached module and symbol lifetime`, () => {
      expectRun(files.executable, [ mode ], { timeout: 5000, stdout: /ABI, absent\/partial drivers, concurrency and cached lifetime passed/ });
    });
  }

  testValue("only exact imported driver functions are selected from an archive", assert.deepEqual,
    () => driverImports("file.o:\ncuInit U\ncuInit U\ncuMemAlloc_v2 U\nnvmlInit_v2 U\nstd_func U\ncuInit T 0 12\nnotcuInit U\n"),
    [ "cuInit", "cuMemAlloc_v2", "nvmlInit_v2" ]);

  test("parameter counts, identifier bounds, exact header types, System32 lookup, and build-only gate hold", () => {
    assert.deepEqual(driverSignatures({ inner: [{ kind: "FunctionDecl", name: "cuInit", inner: [{ kind: "ParmVarDecl" }, { kind: "UnusedAttr" }]}]},
      [ "cuInit" ]), [{ name: "cuInit", count: 1 }]);
    assertThrowsEach(([ ast, names ]) => driverSignatures(ast, names), [
      [[{ inner: []}, [ "cuMissing" ]], /absent from the selected SDK/ ],
      [[{ kind: "FunctionDecl", name: "cuInit", variadic: true }, [ "cuInit" ]], /Variadic/ ],
      [[{ inner: [{ kind: "FunctionDecl", name: "cuInit" }, { kind: "FunctionDecl", name: "cuInit", inner: [{ kind: "ParmVarDecl" }]}]}, [ "cuInit" ]], /Ambiguous/ ],
    ]);
    assertThrowsEach((entry) => forwardingSource([ entry ]), [
      { name: "cuBad;evil()", count: 0 }, { name: "driverCall", count: 0 },
      { name: "cuInit", count: -1 }, { name: "cuInit", count: 1.5 }, { name: "cuInit", count: 33 },
    ], /Invalid driver forwarding/);
    const src = forwardingSource(entries);
    for (const { name } of entries) { assert.ok(src.includes(`Signature<decltype(&::${name})>`)); }
    assert.doesNotMatch(src, /getenv|RTLD_DEFAULT|reinterpret_cast<.*\(\*\)/);
    assert.match(read("runtime/system-driver.h"), /LoadLibraryExA\([\s\S]*LOAD_LIBRARY_SEARCH_SYSTEM32\)/);
    checkBuildGate("native-cuda-adapter.js");
  });
});

test.describe("Native Level Zero V2 original-code isolation", { skip: process.platform !== "linux" }, () => {
  test("import safety, build-only admission, opaque V2 bridge, CMake graphs, and no-driver proof hold", (t) => {
    expectRun(process.execPath, [ "-e", 'require("./scripts/native-level-zero-adapter")' ],
      { cwd: repo, env: { ...process.env, PATH: "/unavailable" }, timeout: 5000, stdout: "", stderr: "" });
    mockEnv(t, { MOM_AOT_BUILD_ONLY: undefined });
    assert.throws(() => isolateLevelZeroAdapter("/missing/archive", "/missing/cxx", "/missing/headers", "/missing/output"), /MOM_AOT_BUILD_ONLY/);
    assertMatches(patch, [ /set\(ADAPTER_V2_LIB_TYPE STATIC\)/, /target_compile_definitions\(ur_adapter_level_zero_v2 PRIVATE UR_STATIC_ADAPTER_LEVEL_ZERO\)/ ]);
    assert.doesNotMatch(patch, /^diff --git .*level_zero\/.*\.(?:cpp|hpp)/m);
    assert.doesNotMatch(patch, /isBMGorNewer|shouldUseV[12]|SYCL_UR_USE_LEVEL_ZERO_V2/);
    const factory = read("tests/native/dpcpp-static/level-zero-v2-factory.cpp");
    assert.match(factory, /table \? ur::level_zero::urAdapterGetDdiTables\(table\) : UR_RESULT_ERROR_INVALID_NULL_POINTER/);
    assert.doesNotMatch(factory, /pfn\w+\s*=|getenv|dlopen/);
    assertMatches(read("scripts/native-level-zero-adapter.js"), [ /isolateCompilerObject\(/, /entryPoints: \[\s*"mom_ur_level_zero_v2_factory"\s*\]/ ]);
    for (const name of [ "UR_BUILD_ADAPTER_L0", "UR_BUILD_ADAPTER_L0_V2" ]) { assert.ok(cmake.includes(`set(${name} ON CACHE BOOL "" FORCE)`)); }
    assertMatches(cmake, [
      /get_target_property\(l0_v2_dependencies ur_adapter_level_zero_v2 LINK_LIBRARIES\)/,
      /target_link_libraries\(mom-ur-level-zero-v2-static INTERFACE "\$\{l0_v2_object\}" \$\{l0_v2_dependencies\}\)/,
    ]);
    assertMatches(staticProof, [
      /mom_ur_level_zero_v2_factory\(nullptr\) != UR_RESULT_ERROR_INVALID_NULL_POINTER/,
      /!v2\.EnqueueExp\.pfnKernelLaunchWithArgsExp/,
      /v2\.Adapter\.pfnGet\(0, nullptr, &count\) != UR_RESULT_ERROR_UNSUPPORTED_VERSION \|\| count/,
    ]);
  });

  directoryTest("real bridge isolation preserves opaque calls without colliding with V1 names", "mom-l0-v2-bridge-", (root) => {
    const headers = path.join(root, "headers"), ur = path.join(headers, "unified-runtime"), options = { timeout: 30000 };
    writeFile(path.join(ur, "ur_api.h"), "#pragma once\nenum ur_result_t {UR_RESULT_SUCCESS,UR_RESULT_ERROR_INVALID_NULL_POINTER};\n");
    writeFile(path.join(ur, "ur_ddi.h"), "#pragma once\nstruct ur_dditable_t {int(*call)(int);};\n");
    const includes = "#include <unified-runtime/ur_api.h>\n#include <unified-runtime/ur_ddi.h>\n";
    const original = writeFile(path.join(root, "original.cpp"), includes +
      "namespace ur::level_zero {static int operation(int x){return x+19;} ur_result_t urAdapterGetDdiTables(ur_dditable_t* t){t->call=operation;return UR_RESULT_SUCCESS;}}\n");
    const cxx = expectRun("sh", [ "-c", 'command -v "$1"', "--", process.env["CXX"] || "c++" ], options).stdout.trim();
    const object = path.join(root, "original.o"), archive = path.join(root, "original.a");
    expectRun(cxx, [ "-std=c++17", "-O2", "-fPIC", "-I", headers, "-c", original, "-o", object ], options);
    expectRun("ar", [ "crs", archive, object ], options);
    const isolated = withEnv({ MOM_AOT_BUILD_ONLY: "1" }, () => isolateLevelZeroAdapter(archive, cxx, headers, path.join(root, "private")));
    const check = writeFile(path.join(root, "check.cpp"), includes +
      'extern "C" ur_result_t mom_ur_level_zero_v2_factory(ur_dditable_t*);\n' +
      "namespace ur::level_zero {ur_result_t urAdapterGetDdiTables(ur_dditable_t*){return UR_RESULT_ERROR_INVALID_NULL_POINTER;}}\n" +
      "int main(){ur_dditable_t t{};return mom_ur_level_zero_v2_factory(nullptr)!=UR_RESULT_ERROR_INVALID_NULL_POINTER||" +
      "mom_ur_level_zero_v2_factory(&t)!=UR_RESULT_SUCCESS||!t.call||t.call(23)!=42;}\n");
    const executable = path.join(root, "check");
    expectRun(cxx, [ "-std=c++17", "-I", headers, check, isolated.object, "-o", executable ], options);
    expectRun(executable, [], options);
  });
});

test.describe("Native static adapter selection without hardware", { skip: process.platform === "win32" }, () => {
  const files = suiteFixture("mom-static-adapters-", (root) => {
    const registry = patchSource(patch, "unified-runtime/source/loader/ur_adapter_registry.hpp");
    const method = registry.slice(registry.indexOf("  bool isAdapterEnabled("), registry.indexOf("  std::vector<"));
    const loader = patchSource(patch, "unified-runtime/source/loader/ur_loader.cpp");
    const start = loader.indexOf("#if defined(UR_STATIC_ADAPTER_LEVEL_ZERO)");
    assert.ok(method.includes("p.filename() == name") && start >= 0);
    const code = `#include <algorithm>\n#include <filesystem>\n#include <vector>\n#include <string>\n#include <cstdlib>\nnamespace fs=std::filesystem;
#define UR_STATIC_ADAPTER_LEVEL_ZERO\n#define UR_STATIC_ADAPTER_LEVEL_ZERO_V2\n#define UR_STATIC_ADAPTER_CUDA\n#define UR_STATIC_ADAPTER_OPENCL
#define MAKE_LIBRARY_NAME(name,version) "lib" name ".so." version
enum {UR_RESULT_SUCCESS=0}; using ur_result_t=int; static unsigned actual=0; static bool failCuda=false;
namespace ur::level_zero {int urAdapterGetDdiTables(int*){actual|=1;return 0;}}
namespace ur::opencl {int urAdapterGetDdiTables(int*){actual|=4;return 0;}}
int mom_ur_cuda_factory(int*){actual|=2;return failCuda?89:0;} int mom_ur_level_zero_v2_factory(int*){actual|=8;return 0;}
struct Platform {int dditable;explicit Platform(void*):dditable(0){}};
struct Registry { bool forced=false; std::vector<std::vector<fs::path>> adaptersLoadPaths;
  bool adaptersForceLoaded()const{return forced;} void markAdapterAsStaticallyLoaded(const char*){} ${method} };
static Registry adapter_registry; static std::vector<Platform> platforms;
int bootstrap(){\n${loader.slice(start)}\nreturn 0; }
int main(int argc,char** argv){ if(argc!=5)return 85;
  unsigned wanted=unsigned(std::atoi(argv[1])); adapter_registry.forced=std::atoi(argv[2])!=0; failCuda=std::atoi(argv[3])!=0;
  const char* names[]={"libur_adapter_level_zero.so.0","libur_adapter_cuda.so.0","libur_adapter_opencl.so.0","libur_adapter_level_zero_v2.so.0"};
  for(unsigned i=0;i<4;++i)if(wanted&(1u<<i))adapter_registry.adaptersLoadPaths.push_back({fs::path("/sdk")/names[i]});
  adapter_registry.adaptersLoadPaths.push_back({"/sdk/libur_adapter_opencl.so.0.untrusted"});
  int result=bootstrap(); unsigned expected=adapter_registry.forced?0:wanted;
  return result!=std::atoi(argv[4])?86:(actual==expected?0:87); }\n`;
    return buildCpp(path.join(root, "selection"), [ writeFile(path.join(root, "selection.cpp"), code) ]);
  });

  testCases([
    ...Array.from({ length: 8 }, (_, mask) => [ `preparsed mask ${mask} registers exactly its selected factories`, mask, 0, 0, 0 ]),
    ...[ 0, 1, 7 ].map((mask) => [ `forced adapter loading suppresses static mask ${mask}`, mask, 1, 0, 0 ]),
    [ "both original Level Zero versions may register while other backends stay excluded", 9, 0, 0, 0 ],
    [ "the unfiltered registry retains all linked adapter versions", 15, 0, 0, 0 ],
    [ "an excluded failing CUDA factory is never invoked", 1, 0, 1, 0 ],
    [ "a selected factory failure is propagated", 2, 0, 1, 89 ],
  ], (_t, mask, force, fail, expected) => expectRun(files.executable, [ mask, force, fail, expected ].map(String), { timeout: 5000 }));

  test("the same original manifest filtering serves every static profile", () => {
    assert.match(read("scripts/native-dpcpp-pins.js"), /adapter \|\| cudaSdk \|\| opencl \?\s*\[\s*"dpcpp-static-adapters\.patch"\s*\]/);
    assert.doesNotMatch(patch, /getenv\(|getenv_tobool\(|getenv_to_map\(/);
  });
});

{
  const { windowsNativeGpuIncludePlan, resolveDpcppCompiler, windowsNativeGpuCudaImages,
    windowsNativeGpuConfig, windowsNativeAcppInputs, windowsNativeAcppGpuConfig } = gpuConfig;
  const varTempDir = (t, prefix) => fs.realpathSync(plainTempDir(t, prefix, "/var/tmp"));
  const input = () => ({
    resourceInclude: "/opt/intel/compiler/lib/clang/23/include", syclInclude: "/src/prepared/dpcpp/sycl/include",
    dpcppInclude: "/sdk/dpcpp/include", dpcppSyclInclude: "/sdk/dpcpp/include/sycl",
    urInclude: "/src/prepared/dpcpp/unified-runtime/include", windowsSdkIncludeRoots: [ ...sdkRoots ],
  });
  const hostSdkAt = (runnerTemp, suffix) => windowsSdkOverlayFixture(path.join(runnerTemp, `mom-native-windows-host-sdk-${suffix}/native-windows-host-sdk-${suffix}`));
  let fixtureSeq = 0;

  function handoffRoot(t, name, suffix) {
    const dir = `/tmp/${name}-${suffix}`; assert.ok(!fs.existsSync(dir), dir); fs.mkdirSync(dir);
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    return dir;
  }

  function dpcppStateFixture(t, suffix, manifestRecord = { source: { tarSha256: "5".repeat(64) }, dpcpp: { archiveSha256: "6".repeat(64) }}) {
    const dpcppRoot = handoffRoot(t, "mom-native-dpcpp-cuda-inputs", suffix), linuxSource = handoffRoot(t, "mom-native-linux-source-prerequisites", suffix);
    const prepared = path.join(linuxSource, "prepared");
    mkdir(path.join(dpcppRoot, "dpcpp/include/sycl")); mkdir(path.join(dpcppRoot, "cuda/include"));
    const manifest = writeJson(path.join(dpcppRoot, "inputs.json"), manifestRecord);
    return { manifestRecord, manifestSha256: fileHash(manifest), prepared, state: {
      name: path.basename(dpcppRoot), root: dpcppRoot, dpcppRoot: path.join(dpcppRoot, "dpcpp"),
      cudaRoot: path.join(dpcppRoot, "cuda"), manifest, linux: { source: linuxSource, sourceName: path.basename(linuxSource), prepared },
    }};
  }

  function cudaImagesFixture(t, options = {}) {
    const suffix = options.suffix || `ci-${Date.now()}-${++fixtureSeq}`, runnerTemp = options.runnerTemp || varTempDir(t, "mom-windows-cuda-images-ci-");
    if (!options.runnerTemp) { mockEnv(t, { RUNNER_TEMP: runnerTemp }); }
    const root = handoffRoot(t, "mom-native-cuda-images-handoff", suffix);
    const archive = path.join(mkdir(path.join(runnerTemp, "incoming")), `native-linux-cuda-images-${suffix}.tar`);
    const include = writeFile(path.join(root, "cuda-images.inc"), "image include fixture\n", { flag: "wx" });
    const sidecar = writeFile(include + ".json", "sidecar fixture\n", { flag: "wx" });
    const resultFile = path.join(root, "result.json"), includeSha = fileHash(include), sidecarSha = fileHash(sidecar);
    const manifest = { sourceSha256: includeSha, images: [{}], resourceBytes: Buffer.byteLength("image include fixture\n") };
    const producerInclude = `/tmp/mom-native-cuda-images-${suffix}/bundle/cuda-images.inc`;
    const writeResult = ({ sourceSha256, images, resourceBytes } = manifest, compilerVersions = [ "12.6", "13.3" ]) => writeJson(resultFile, {
      format: "mom-cuda-image-build-v1", include: producerInclude, sidecar: producerInclude + ".json",
      compilerVersions, plannedImages: images.length, embeddedBytes: resourceBytes, sourceSha256,
    });
    const readImages = (file, sourceRoot) => {
      assert.equal(file, include); assert.equal(sourceRoot, repo);
      return { files: { [include]: includeSha, [sidecar]: sidecarSha }, manifest };
    };
    writeResult(); ciTar.packState(archive, "/tmp", [ path.basename(root) ]);
    return { suffix, archive, root, include, sidecar, resultFile, includeSha, sidecarSha, manifest, writeResult, readImages,
      input: () => ({ archive, bundleSha256: fileHash(archive), root }) };
  }

  function validCudaImageBundle(t, mutate = false) {
    const root = varTempDir(t, "mom-windows-cuda-valid-"), { file: headerFile, roots: includeRoots } = makeHeaderPack(root);
    const compilers = [[ 12, 6, [ 80 ]], [ 13, 3, [ 80, 120 ]]].map(([ major, minor, supportedArchs ]) => ({
      major, minor, supportedArchs,
      inputs: fileHashes([ writeFile(path.join(root, `nvrtc-${major}.${minor}.bin`), `NVRTC ${major}.${minor}\n`), headerFile, headerFile + ".json" ]),
    }));
    const artifacts = artifactsFor(cudaImages.planCudaImages(compilers), includeRoots);
    if (mutate) {
      const selected = artifacts.find((a) => a.job.format === "ptx");
      selected.data = Buffer.from(selected.data.toString("ascii").replace("NVRTC fixture", "NVRTC changed fixture"), "ascii");
      selected.metadata.outputBytes = selected.data.length;
    }
    return cudaImages.generateCudaImageBundle({ repo, compilers, artifacts, headerPacks: { "12.6": headerFile, "13.3": headerFile }});
  }

  function acppFixture(t) {
    const suffix = `ci-${String(Date.now()).slice(-11)}${String(process.pid % 100000).padStart(5, "0")}${String(++fixtureSeq).padStart(3, "0")}-77`;
    const runnerTemp = varTempDir(t, "mom-windows-acpp-ci-"), root = handoffRoot(t, "mom-native-acpp-cuda-hip-sdk", suffix);
    const sourceState = handoffRoot(t, "mom-native-acpp-prerequisites", suffix), build = path.join(root, "build"), sourceRoot = path.join(sourceState, "prepared/acpp");
    const archive = path.join(mkdir(path.join(runnerTemp, "incoming")), `native-linux-acpp-cuda-hip-sdk-${suffix}.tar`);
    mockEnv(t, { RUNNER_TEMP: runnerTemp });
    const generatedInclude = path.join(build, "include"), plugin = writeFile(path.join(build, "src/compiler/libacpp-clang.so"), "fixture ACPP plugin\n", { flag: "wx" });
    const configFile = writeFile(path.join(generatedInclude, "hipSYCL/common/config.hpp"), "#define MOM_ACPP_CONFIG_FIXTURE 1\n", { flag: "wx" });
    writeFile(path.join(generatedInclude, "hipSYCL/common/generated.hpp"), "#pragma once\n", { flag: "wx" });
    const sourceHeaderRel = "include/hipSYCL/glue/llvm-sscp/hcf_registration.hpp";
    const sourceHeader = writeFile(path.join(sourceRoot, ...sourceHeaderRel.split("/")), "#pragma once\n", { flag: "wx" });
    const sourceReceiptFile = writeJson(path.join(sourceState, "prepared/sources.json"), {
      version: 2, target: "acpp", status: "PASS", compiled: false, buildOnly: true, publicationQualified: false,
      prepared: { acpp: { root: sourceRoot, revision: syclRevision, files: { [sourceHeaderRel]: fileHash(sourceHeader) }}},
    });
    const cxx = "/opt/intel/oneapi/compiler/2026.2/bin/icpx", cc = "/opt/intel/oneapi/compiler/2026.2/bin/icx";
    const inputs = { source: sourceRoot, build, cxx, flags: [ "--ld-path=/llvm/bin/ld.lld", `-fplugin=${plugin}`, `-fpass-plugin=${plugin}` ],
      libraries: [ path.join(build, "src/runtime/libacpp-rt.a") ], links: [ "-ldl", "-lpthread" ]};
    const shared = { hostCompilers: { cc, cxx }, hostCompilerInputs: { [cc]: "4".repeat(64), [cxx]: "5".repeat(64) },
      compilerVersions: { [cc]: "Intel 2026.2", [cxx]: "Intel 2026.2" }, fingerprints: { [cxx]: "3".repeat(64) },
      recipe: require("../scripts/native-release-sdk-inputs").currentStaticSyclRecipe() };
    const result = { version: 1, backend: "cuda-hip", cudaVersion: 12090, revision: syclRevision, inputs, ...shared,
      libraries: { [inputs.libraries[0]]: "6".repeat(64) }, buildOnly: true, executed: false, publicationQualified: false };
    const plan = { version: "21.1.8", admitted: { source: sourceRoot, revision: syclRevision }, commands: [[ "cmake", "configure" ], [ "cmake", "build" ]], ...shared };
    const repack = () => { fs.rmSync(archive, { force: true }); ciTar.packState(archive, "/tmp", [ path.basename(root) ]); };
    const packProducer = (mutate) => {
      const producer = { result: structuredClone(result), plan: structuredClone(plan) }; mutate?.(producer);
      writeJson(path.join(root, "result.json"), producer.result); writeJson(path.join(root, "plan.json"), producer.plan); repack();
    };
    packProducer();
    return { suffix, runnerTemp, archive, root, build, sourceRoot, sourceReceiptFile, sourceHeader, plugin, configFile,
      generatedInclude, repack, packProducer, input: () => ({ archive, bundleSha256: fileHash(archive), root, sourceRoot }) };
  }

  function clangAliases(root, version) {
    const clangBin = path.join(root, "bin/clang"), clangxx = path.join(root, "bin/clang++");
    fs.symlinkSync("clang-" + version, clangBin); fs.symlinkSync("clang", clangxx);
    return { clang: clangBin, clangxx };
  }

  function acppGpuFixture(t) {
    const acpp = acppFixture(t), { suffix } = acpp, windowsSdk = hostSdkAt(acpp.runnerTemp, suffix);
    const toolsRoot = handoffRoot(t, "mom-native-llvm-tools-fixture", suffix), frontendRoot = handoffRoot(t, "mom-native-llvm-acpp-frontend-fixture", suffix);
    const hipRoot = handoffRoot(t, "native-rocm-hip-headers", suffix), hipInclude = path.join(hipRoot, "include");
    const hipHeader = writeFile(path.join(hipInclude, "hip/hip_runtime_api.h"), "/* HIP fixture */\n");
    const record = (root, name, bytes, mode = 0o755) => {
      const file = writeFile(path.join(root, name), bytes, mode);
      return [ name, { path: name, type: "file", sha256: fileHash(file), bytes: fs.statSync(file).size, mode }];
    };
    const toolFiles = Object.fromEntries([ "llvm-nm", "llvm-readobj", "llvm-objcopy" ].map((name) => record(toolsRoot, "bin/" + name, `fixture ${name}\n`)));
    const frontendFiles = Object.fromEntries([
      record(frontendRoot, "bin/clang-21", "fixture clang executable\n"),
      record(frontendRoot, "lib/clang/21/include/stddef.h", "/* fixture resource */\n", 0o644),
      [ "bin/clang", { path: "bin/clang", type: "symlink", target: "clang-21" }], [ "bin/clang++", { path: "bin/clang++", type: "symlink", target: "clang" }],
    ]);
    const { state: dpcppState, manifestRecord: dpcppManifest } = dpcppStateFixture(t, suffix);
    const baseInput = { windowsSdkRoot: windowsSdk.root, windowsSdkPins: windowsSdk.pins, toolsRoot, toolsExpectation: { handoffSha256: "7".repeat(64) },
      frontendRoot, frontendExpectation: { handoffSha256: "8".repeat(64) }, acpp: acpp.input(), suffix };
    const frontend = { ...clangAliases(frontendRoot, 21), resourceInclude: path.join(frontendRoot, "lib/clang/21/include") };
    return { suffix, acpp, toolsRoot, frontendRoot, windowsSdk, frontend, toolFiles, dpcppState, dpcppManifest, input: baseInput, hipRoot, hipInclude, hipHeader,
      frontendHandoff: { ...frontend, sourceArchive: path.join(frontendRoot, "llvm-project-21.1.8.src.tar.xz"), files: frontendFiles },
      hipInput: { ...baseInput, hipHeaders: { root: hipRoot, handoffSha256: "9".repeat(64) }}};
  }

  const loaderKeys = [ "LD_TRACE_LOADED_OBJECTS", "LD_PROFILE", "DYLD_PRINT_LIBRARIES" ];
  function mockAcppGpuReaders(t, f, queryState = {}) {
    t.mock.method(rocmHipHeaders, "rocmHipHeaderInputs", (root, exp) => {
      if (queryState.rejectHip) { throw new Error("HIP header receipt changed"); }
      assert.equal(root, f.hipRoot); assert.deepEqual(exp, { handoffSha256: "9".repeat(64) });
      return { include: f.hipInclude, files: { [f.hipHeader]: fileHash(f.hipHeader) }, manifestSha256: "a".repeat(64), handoffSha256: exp.handoffSha256 };
    });
    const pinned = (directory, expectedPins, readFn) => (root, exp) => { assert.equal(root, directory); assert.deepEqual(exp, expectedPins); return readFn(); };
    const toolRoot = path.join(f.toolsRoot, "bin");
    t.mock.method(windowsHostSdkReader, "windowsHostSdkInputs", pinned(f.windowsSdk.root, f.windowsSdk.pins, () => f.windowsSdk.admitted));
    t.mock.method(linuxLlvmToolReader, "linuxLlvmToolHandoffInputs", pinned(f.toolsRoot, f.input.toolsExpectation, () => ({ toolRoot, llvmNm: path.join(toolRoot, "llvm-nm"), files: f.toolFiles })));
    t.mock.method(linuxLlvmToolReader, "linuxLlvmAcppFrontendInputs", pinned(f.frontendRoot, f.input.frontendExpectation, () => ({ ...f.frontendHandoff })));
    t.mock.method(preparedSdkSources, "verifyPreparedSdkSources", readJson);
    return t.mock.method(childProcess, "spawnSync", (command, args, options) => {
      assert.ok(command === f.frontend.clang || command === f.frontend.clangxx);
      assertFields(options, { timeout: 10000, maxBuffer: 1 << 20 });
      assert.equal(options.env.INCLUDE ?? options.env.LIB, undefined);
      for (const k of loaderKeys) { assert.equal(options.env[k], undefined); }
      return { error: undefined, signal: null, status: 0, stderr: "",
        stdout: args[0] === "--version" ? (queryState.version || "clang version 21.1.8\n") : (queryState.resourceDir || path.dirname(f.frontend.resourceInclude)) + "\n" };
    }).mock;
  }

  function dpcppFixture(t) {
    const root = tempDir(t, "mom-windows-dpcpp-config-"), version = `clang version 23.0.0git (https://github.com/intel/llvm ${pins.source})`;
    const resourceInclude = mkdir(path.join(root, "lib/clang/23/include"));
    const replies = { "--version": version, "--print-resource-dir": path.dirname(resourceInclude) };
    const marker = writeFile(path.join(root, ".mom-toolchain-sha256"), pins.sdk + "\n");
    writeFile(path.join(root, "bin/clang-23"), `#!${process.execPath}\nconst r=${JSON.stringify(replies)};if(!Object.hasOwn(r,process.argv[2]))process.exit(1);console.log(r[process.argv[2]]);\n`, 0o755);
    const { clang: clangBin, clangxx } = clangAliases(root, 23);
    const query = (overrides = {}) => (command, [ flag ]) => {
      if (!Object.hasOwn(replies, flag)) { return { status: 1, signal: null, stdout: "" }; }
      const reply = (command === clangxx ? overrides.clangxx : overrides.clang)?.[flag] ?? replies[flag];
      return { status: 0, signal: null, stdout: flag === "--version" ? reply + "\n" : reply };
    };
    return { root, resourceInclude, query, record: { root, archiveSha256: pins.sdk, marker: { path: marker, sha256: fileHash(marker) },
      clang: { path: clangBin, sha256: fileHash(clangBin) }, clangxx: { path: clangxx, sha256: fileHash(clangxx) }, clangVersion: version }};
  }

  test.describe("Windows oneAPI GPU config path derivation", { skip: process.platform !== "linux" && "Linux Windows cross-build config" }, () => {
    test("derives include order and headers, validates DPC++ compiler queries, and scopes CUDA image descriptor shape", (t) => {
      const plan = windowsNativeGpuIncludePlan(input());
      assert.deepEqual(plan.includeRoots, [ "/opt/intel/compiler/lib/clang/23/include", "/src/prepared/dpcpp/sycl/include",
        "/sdk/dpcpp/include", "/sdk/dpcpp/include/sycl", "/src/prepared/dpcpp/unified-runtime/include", ...sdkRoots ]);
      assert.deepEqual(plan.dpcppHeaders, [ "CL/cl.h", "CL/cl_ext.h", "CL/cl_platform.h", "CL/cl_version.h", "sycl/device_aspect_macros.hpp",
        "sycl/feature_test.hpp", "sycl/version.hpp", "unified-runtime/ur_api.h", "unified-runtime/ur_api_funcs.def" ].map((rel) => path.join("/sdk/dpcpp/include", rel)));
      assert.deepEqual(plan.urHeaders, [ "ur_api.h", "ur_api_funcs.def" ].map((rel) => path.join("/src/prepared/dpcpp/unified-runtime/include/unified-runtime", rel)));

      assertThrowsEach((mutate) => { const c = input(); mutate(c); return windowsNativeGpuIncludePlan(c); }, [
        [ (c) => { c.windowsSdkIncludeRoots[0] = "/physical/sdk/msvc/include"; }, /pinned physical and SDK VFS layout/ ],
        [ (c) => { c.windowsSdkIncludeRoots[1] = "/mom-sdk/msvc/include"; }, /pinned physical and SDK VFS layout/ ],
        [ (c) => { c.windowsSdkIncludeRoots[2] = "mom-sdk/sdk/include/shared"; }, /pinned physical and SDK VFS layout/ ],
        [ (c) => { c.dpcppSyclInclude = "/other/sycl"; }, /beneath the admitted SDK include root/ ],
      ]);

      const f = dpcppFixture(t), resolve = (overrides) => resolveDpcppCompiler(f.root, f.record, {}, f.query(overrides)), res = resolve();
      assertFields(res, { tools: { clang: path.join(f.root, "bin/clang++"), clangC: path.join(f.root, "bin/clang") }, resourceInclude: path.join(f.root, "lib/clang/23/include") });
      assertFields(res.inputs, { [f.record.clang.path]: f.record.clang.sha256, [f.record.clangxx.path]: f.record.clangxx.sha256 });
      assertThrowsEach(resolve, [
        [{ clangxx: { "--version": "clang version 99.0" }}, /Use the matching pinned DPC\+\+ Engineering SDK/ ],
        [{ clangxx: { "--print-resource-dir": tempDir(t, "mom-dpcpp-outside-") }}, /outside the admitted SDK/ ],
        [{ clang: { "--print-resource-dir": f.resourceInclude }}, /resource directories differ/ ],
      ]);

      const raceF = dpcppFixture(t), ordinary = raceF.query();
      assert.throws(() => resolveDpcppCompiler(raceF.root, raceF.record, {}, (cmd, args) => {
        if (cmd.endsWith("clang++") && args[0] === "--print-resource-dir") { fs.appendFileSync(raceF.record.clang.path, "race\n"); }
        return ordinary(cmd, args);
      }), /changed during compiler queries/);
      assert.throws(() => resolveDpcppCompiler(raceF.root, raceF.record, {}, ordinary), /differs from its receipt/);

      const cfg = { version: 1, profile: "dpcpp", tools: { clang: "/sdk/clang++", clangC: "/sdk/clang", llvmNm: "/tools/llvm-nm",
        llvmReadobj: "/tools/llvm-readobj", llvmObjcopy: "/tools/llvm-objcopy" }, includeRoots: [ "/sdk/include" ], overlay: "/sdk/overlay.yaml",
      cuda: { sdk: "/cuda", images: "/images/cuda-images.inc" }};
      assert.equal(validateWindowsGpuConfig(cfg), cfg);
      assertThrowsEach((override) => validateWindowsGpuConfig({ ...cfg, ...override }), [
        [{ cuda: { ...cfg.cuda, bundle: "/untrusted.tar" }}, /needs explicit CUDA/ ],
        [{ profile: "dpcpp-opencl" }, /CUDA inputs are not valid/ ], [{ profile: "oneapi" }, /CUDA inputs are not valid/ ],
      ]);
    });

    fixtureTest("binds CUDA image results to external pins, current-source validation, and original tar member bytes", cudaImagesFixture, (f, t) => {
      const mocked = t.mock.method(cudaImages, "cudaImageInputs", f.readImages), admitted = windowsNativeGpuCudaImages(f.input(), f.suffix);
      assert.ok(mocked.mock.callCount() && admitted.include === f.include);
      assertFields(admitted.hashes, { bundleSha256: fileHash(f.archive), sidecarSha256: f.sidecarSha });
      assertThrowsEach((inp) => windowsNativeGpuCudaImages(inp, f.suffix), [
        [{ ...f.input(), bundleSha256: "0".repeat(64) }, /external same-run pin/ ],
        [{ ...f.input(), unexpected: true }, /exact same-run artifact contract/ ],
      ]);
      f.writeResult({ ...f.manifest, sourceSha256: "0".repeat(64) });
      assert.throws(() => windowsNativeGpuCudaImages(f.input(), f.suffix), /result, current-source sidecar/);
      f.writeResult();
      t.mock.restoreAll();
      t.mock.method(cudaImages, "cudaImageInputs", () => { throw new Error("stale maintained CUDA source fixture"); });
      assert.throws(() => windowsNativeGpuCudaImages(f.input(), f.suffix), /stale maintained CUDA source fixture/);
      t.mock.restoreAll();

      const writeBundle = (b) => { writeFile(f.include, b.source); writeJson(f.sidecar, b.manifest, true); f.writeResult(b.manifest, b.manifest.compilers.map((r) => `${r.major}.${r.minor}`).sort()); };
      writeBundle(validCudaImageBundle(t)); fs.unlinkSync(f.archive); ciTar.packState(f.archive, "/tmp", [ path.basename(f.root) ]);
      writeBundle(validCudaImageBundle(t, true));
      assert.doesNotThrow(() => cudaImages.cudaImageInputs(f.include, repo));
      assert.throws(() => windowsNativeGpuCudaImages(f.input(), f.suffix), /Restored CUDA image files differ from the original externally pinned tar members/);
    });

    test.describe("Windows ACPP full-tar input admission", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
      fixtureTest("joins pinned archive, receipts, plugin, and source header while rejecting stale recipes or wrong flags", acppFixture, (f, t) => {
        const verify = t.mock.method(preparedSdkSources, "verifyPreparedSdkSources", (file, target) => {
          assert.equal(file, f.sourceReceiptFile); assert.equal(target, "acpp"); return readJson(file);
        });
        const admitted = windowsNativeAcppInputs(f.input(), f.suffix);
        assert.equal(verify.mock.callCount(), 2);
        assertFields(admitted, { source: f.sourceRoot, generatedInclude: f.generatedInclude, plugin: f.plugin });
        assertFields(admitted.hashes, { bundleSha256: fileHash(f.archive), pluginSha256: fileHash(f.plugin),
          generatedConfigSha256: fileHash(f.configFile), sourceHeaderSha256: fileHash(f.sourceHeader) });
        assert.deepEqual(admitted.generatedFiles.map((x) => x.path), [ "hipSYCL/common/config.hpp", "hipSYCL/common/generated.hpp" ]);

        assertThrowsEach(([ inp, sfx ]) => windowsNativeAcppInputs(inp, sfx), [
          [[{ ...f.input(), bundleSha256: "0".repeat(64) }, f.suffix ], /external same-run pin/ ],
          [[ f.input(), f.suffix + "1" ], /canonical same-run roots/ ],
          [[{ ...f.input(), unexpected: "/tmp/other" }, f.suffix ], /same-run Linux handoff/ ],
        ]);
        assertThrowsEach((mutate) => { f.packProducer(mutate); return windowsNativeAcppInputs(f.input(), f.suffix); }, [
          [ ({ result, plan }) => { result.recipe.graph["scripts/native-sycl-inputs.js"] = "0".repeat(64); plan.recipe = result.recipe; }, /Transported AdaptiveCpp SDK recipe source inputs are stale/ ],
          [ (x) => { x.result.backend = "hip"; }, /Original ACPP receipt\/plan/ ],
          [ (x) => { x.result.revision = "0".repeat(40); }, /Original ACPP receipt\/plan/ ],
          [ (x) => { x.result.inputs.flags[1] = "-fplugin=/tmp/other.so"; }, /Original ACPP flags/ ],
          [ (x) => { x.plan.admitted.revision = "0".repeat(40); }, /Original ACPP receipt\/plan/ ],
        ]);
      });

      fixtureTest("enforces config header location, tar-member byte match, symlink/depth/width bounds, budget, and source recheck", acppFixture, (f, t) => {
        const verify = t.mock.method(preparedSdkSources, "verifyPreparedSdkSources", readJson).mock;
        const genHdr = path.join(f.generatedInclude, "hipSYCL/common/generated.hpp"), readAcpp = () => windowsNativeAcppInputs(f.input(), f.suffix);
        assertTamperedFiles([
          path.join(f.root, "result.json"), path.join(f.root, "plan.json"), f.plugin, f.configFile,
          [ genHdr, /generated header differs from the externally pinned tar member/ ],
        ], readAcpp, /differs from the externally pinned tar member/, (file) => fs.appendFileSync(file, "\n"));

        const badSource = /does not bind the required HCF registration header/;
        verify.mockImplementationOnce((file) => ({ ...readJson(file), prepared: { acpp: { ...readJson(file).prepared.acpp, root: "/tmp/other-acpp-source" }}}));
        assert.throws(readAcpp, badSource);

        const savedSourceHdr = fs.readFileSync(f.sourceHeader);
        verify.resetCalls();
        verify.mockImplementationOnce((file) => { fs.appendFileSync(f.sourceHeader, "changed\n"); return readJson(file); }, 1);
        assert.throws(readAcpp, badSource); assert.equal(verify.callCount(), 2);
        fs.writeFileSync(f.sourceHeader, savedSourceHdr);

        const clock = { now: 1000000000000 };
        t.mock.method(Date, "now", () => clock.now);
        for (const [ method, minutes, duration ] of [[ "listState", 5, 180000 ], [ "tarExpandedBytes", 2, 119500 ]]) {
          const original = ciTar[method];
          t.mock.method(ciTar, method, (arc, inp, timeout) => { assert.equal(timeout, minutes * 60000); const r = original(arc, inp, timeout); clock.now += duration; return r; });
        }
        assert.throws(readAcpp, /shared five-minute budget/);
        t.mock.restoreAll();

        withSymlinkSwap(genHdr, genHdr + ".bak", false, () => assert.throws(readAcpp, /contains a symlink/));

        const savedCfg = fs.readFileSync(f.configFile), altDir = path.join(f.build, "alternate");
        for (const relocate of [ false, true ]) {
          fs.rmSync(f.configFile, { force: true });
          if (relocate) { writeFile(path.join(altDir, "include/hipSYCL/common/config.hpp"), "#pragma once\n"); }
          f.repack(); assert.throws(readAcpp, /omits the generated hipSYCL config/);
        }
        fs.rmSync(altDir, { recursive: true, force: true }); writeFile(f.configFile, savedCfg);

        writeFile(path.join(f.generatedInclude, ...Array.from({ length: 9 }, (_, i) => "d" + i), "leaf.hpp"), "#pragma once\n");
        f.repack(); assert.throws(readAcpp, /depth bound/);
        fs.rmSync(path.join(f.generatedInclude, "d0"), { recursive: true });

        for (let i = 0; i < 129; i++) { mkdir(path.join(f.generatedInclude, "empty" + i)); }
        f.repack(); assert.throws(readAcpp, /directory bound/);
      });
    });

    test.describe("Windows SYCL and ACPP GPU config composition", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
      test("shares DPC++ compiler/header checks locally and forwards externally verified manifest pins in CI", (t) => {
        const sdk = dpcppFixture(t), root = tempDir(t, "mom-local-windows-gpu-config-"), sourceRoot = path.join(root, "source");
        const host = windowsSdkOverlayFixture(path.join(root, "host")).admitted;
        const plan = windowsNativeGpuIncludePlan({
          resourceInclude: sdk.resourceInclude, syclInclude: mkdir(path.join(sourceRoot, "sycl/include")),
          urInclude: path.join(sourceRoot, "unified-runtime/include"), dpcppInclude: path.join(sdk.root, "include"),
          dpcppSyclInclude: mkdir(path.join(sdk.root, "include/sycl")), windowsSdkIncludeRoots: sdkRoots,
        });
        for (const file of [ ...plan.dpcppHeaders, ...plan.urHeaders ]) { writeFile(file, "#pragma once\n"); }
        for (const name of [ "llvm-nm", "llvm-readobj", "llvm-objcopy" ]) { writeFile(path.join(sdk.root, "bin", name)); }
        const localInput = { compilerRoot: sdk.root, sourceRoot, dpcppRoot: sdk.root, dpcppManifest: { dpcpp: sdk.record }, host,
          tools: { llvmNm: path.join(sdk.root, "bin/llvm-nm"), toolRoot: path.join(sdk.root, "bin") }, cudaImages: null };
        const localRes = gpuConfig.composeWindowsDpcppGpuConfig("dpcpp-opencl", localInput);
        assertFields(localRes.config, { profile: "dpcpp-opencl", includeRoots: plan.includeRoots });
        assert.ok(localRes.compiler.root === sdk.root && Object.keys(localRes.selectedHeaders).length === 11 && !Object.hasOwn(localRes.config, "runAttempt"));
        assert.equal(localRes.configSha256, sha256(localRes.configBytes));
        fs.appendFileSync(plan.urHeaders[0], "// changed\n");
        assert.throws(() => gpuConfig.composeWindowsDpcppGpuConfig("dpcpp-opencl", localInput), /Unified Runtime headers differ/);
        assert.throws(() => gpuConfig.composeWindowsDpcppGpuConfig("dpcpp", localInput), /requires admitted CUDA images/);

        const suffix = `ci-${Date.now()}-${++fixtureSeq}`, runnerTemp = varTempDir(t, "mom-windows-gpu-config-");
        const { state, manifestRecord, manifestSha256, prepared } = dpcppStateFixture(t, suffix, { source: { tarSha256: "1".repeat(64) }, dpcpp: { archiveSha256: "2".repeat(64) }});
        const dpcppSrcRoot = path.join(prepared, "windows/dpcpp");
        mkdir(path.join(dpcppSrcRoot, "sycl/include")); mkdir(path.join(dpcppSrcRoot, "unified-runtime/include"));
        const sourcesFile = writeJson(path.join(prepared, "windows/sources.json"), { target: "windows", prepared: { dpcpp: { root: dpcppSrcRoot }}});
        const windowsSdk = hostSdkAt(runnerTemp, suffix), auditReached = new Error("DPC++ audit reached");
        t.mock.method(preparedSdkSources, "verifyPreparedSdkSources", (file, target) => { assert.equal(file, sourcesFile); assert.equal(target, "windows"); return readJson(file); });
        t.mock.method(dpcppInputs, "auditDpcppCudaInputs", (st, mf, pin) => { assert.equal(st, state); assert.deepEqual(mf, manifestRecord); assert.equal(pin, manifestSha256); throw auditReached; });
        assert.throws(() => windowsNativeGpuConfig("dpcpp-opencl", {
          windowsSdkRoot: windowsSdk.root, windowsSdkPins: windowsSdk.pins, windowsSourcesFile: sourcesFile,
          dpcppState: state, dpcppManifestSha256: manifestSha256, toolsRoot: path.join(runnerTemp, "tools"),
          toolsExpectation: { handoffSha256: "3".repeat(64) }, compilerRoot: state.dpcppRoot, suffix,
        }), (err) => err === auditReached);
      });

      test("composes ACPP HIP and CUDA descriptors, sanitizes loader env, and rejects unpinned or cross-profile inputs", (t) => {
        const f = acppGpuFixture(t), queryState = {}, queries = mockAcppGpuReaders(t, f, queryState);
        t.mock.method(dpcppInputs, "auditDpcppCudaInputs", () => { throw new Error("HIP must not admit DPC++/CUDA inputs"); });
        const hipRes = windowsNativeAcppGpuConfig("acpp-hip", f.hipInput), cfg = hipRes.config;
        const localHipInput = { host: f.windowsSdk.admitted, tools: { llvmNm: path.join(f.toolsRoot, "bin/llvm-nm"), toolRoot: path.join(f.toolsRoot, "bin") },
          acpp: { source: f.acpp.sourceRoot, generatedInclude: f.acpp.generatedInclude, plugin: f.acpp.plugin },
          frontend: { ...f.frontend }, hipInclude: f.hipInclude, cuda: null };
        const localHip = gpuConfig.composeWindowsAcppGpuConfig("acpp-hip", localHipInput);
        assert.deepEqual(localHip.configBytes, hipRes.configBytes); assert.equal(localHip.configSha256, hipRes.configSha256);
        assert.throws(() => gpuConfig.composeWindowsAcppGpuConfig("acpp-cuda", localHipInput), /only its selected CUDA or HIP/);
        assert.deepEqual(Object.keys(cfg).sort(), [ "acpp", "includeRoots", "overlay", "profile", "tools", "version" ]);
        assertFields(cfg, { acpp: localHipInput.acpp, includeRoots: [ f.frontend.resourceInclude, f.hipInclude, path.join(f.acpp.sourceRoot, "include"), f.acpp.generatedInclude, ...sdkRoots ]});
        assert.equal(hipRes.configSha256, sha256(hipRes.configBytes));
        assert.equal(hipRes.configBytes.toString("utf8"), JSON.stringify(cfg, null, 2) + "\n");
        assert.equal(hipRes.admittedInputHashes.acpp.bundleSha256, fileHash(f.acpp.archive));
        assert.equal(hipRes.admittedInputHashes.linuxLlvmAcppFrontend.version, "21.1.8");
        assert.deepEqual(hipRes.admittedInputHashes.hipHeaders?.files, { [f.hipHeader]: fileHash(f.hipHeader) });
        assert.equal(queries.callCount(), 4);

        const injectedSpawn = t.mock.fn(childProcess.spawnSync);
        withEnv(Object.fromEntries(loaderKeys.map((k) => [ k, "1" ])), () => gpuConfig.resolveAcppFrontend(f.frontendRoot, f.frontendHandoff, injectedSpawn));
        assert.equal(injectedSpawn.mock.callCount(), 4);
        assert.throws(() => windowsNativeAcppGpuConfig("acpp-hip", f.input), /same-run SDK, tool and frontend/);
        for (const [ key, value, error ] of [
          [ "rejectHip", true, /HIP header receipt changed/ ], [ "version", "clang version 22.0.0\n", /same pinned LLVM 21.1.8/ ],
          [ "resourceDir", path.join(f.frontendRoot, "lib/clang/22"), /resource directory differs/ ],
        ]) {
          queries.resetCalls(); queryState[key] = value;
          assert.throws(() => windowsNativeAcppGpuConfig("acpp-hip", f.hipInput), error);
          if (key === "resourceDir") { assert.ok(queries.callCount() >= 3); }
          delete queryState[key];
        }
        t.mock.restoreAll();

        const cudaF = acppGpuFixture(t), cudaQueries = mockAcppGpuReaders(t, cudaF);
        const images = cudaImagesFixture(t, { suffix: cudaF.suffix, runnerTemp: cudaF.acpp.runnerTemp }), manifestSha = fileHash(cudaF.dpcppState.manifest);
        t.mock.method(rocmHipHeaders, "rocmHipHeaderInputs", () => { throw new Error("CUDA must not admit HIP headers"); });
        const audit = t.mock.method(dpcppInputs, "auditDpcppCudaInputs", (st, mf, pin) => { assert.equal(st, cudaF.dpcppState); assert.deepEqual(mf, cudaF.dpcppManifest); assert.equal(pin, manifestSha); return mf; });
        t.mock.method(cudaImages, "cudaImageInputs", images.readImages);
        const cudaInput = { ...cudaF.input, dpcppState: cudaF.dpcppState, dpcppManifestSha256: manifestSha, cudaImages: images.input() };
        const cudaRes = windowsNativeAcppGpuConfig("acpp-cuda", cudaInput);
        assertFields(cudaRes.config, { profile: "acpp-cuda", cuda: { sdk: cudaF.dpcppState.cudaRoot, images: images.include }});
        assert.ok(audit.mock.callCount() === 1 && cudaQueries.callCount() === 4);
        assert.deepEqual(cudaRes.admittedInputHashes.cudaImages, {
          bundleSha256: fileHash(images.archive), includeSha256: images.includeSha, sidecarSha256: images.sidecarSha, resultSha256: fileHash(images.resultFile),
        });
        assert.equal(cudaRes.admittedInputHashes.dpcppCuda?.manifestSha256, manifestSha);
        assertThrowsEach(([ profile, inp ]) => windowsNativeAcppGpuConfig(profile, inp), [
          [[ "acpp-hip", { ...cudaF.input, dpcppState: cudaF.dpcppState }], /same-run SDK, tool and frontend/ ],
          [[ "acpp-cuda", { ...cudaInput, suffix: "../77" }], /same-run SDK, tool and frontend/ ],
          [[ "acpp-cuda", { ...cudaInput, frontendExpectation: { handoffSha256: "bad" }}], /same-run SDK, tool and frontend/ ],
          [[ "acpp-cuda", { ...cudaInput, dpcppManifestSha256: "bad" }], /ACPP CUDA inputs/ ],
          [[ "dpcpp", cudaF.input ], /Unsupported Windows ACPP/ ],
        ]);
      });
    });
  });
}
