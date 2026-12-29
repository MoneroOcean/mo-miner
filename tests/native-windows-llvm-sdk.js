"use strict";

const { test, assert, fs, path, repo, assertFields, assertIncludes, assertMatches, assertThrowsEach, expectRun,
  fixtureTest, mkdir, readJson, sha256, tempDir, trySymlink, writeFile, writeJson, spawnSync, elfExecutable,
  initGitRepo, assertProperties, directoryTest, cppWarnings, extractBetween, extractCppBlock, assertRows,
  writeFiles } = require("./common/host-test");
const { validateWindowsLlvmSdkConfig } = require("../scripts/build-native-windows-controller");
const { archiveSha256, buildPhases, windowsLlvmSdkPlan, llvmSourceSnapshot, verifyArchiveCatalog,
  llvmStaticArchiveTargets, verifyBuildPhases, verifyIntelCompilerIdentity, verifyCMakeCache, auditCompileCommands,
  verifyWindowsLlvmAdmission, windowsLlvmConfiguredInputFiles, windowsLlvmConfiguredFiles,
  verifyWindowsLlvmCompileCommands, buildWindowsLlvmSdk, auditWindowsLlvmAdmission,
  llvmBuildOutputs } = require("../scripts/build-native-windows-llvm-sdk");
const { fileHash, buildFileInputs } = require("../scripts/build-source-inputs");
const { sdkFixture, assertCrossPlan, writeCodeModel, writeCompilerIds, cacheText,
  writeWindowsDeviceResourcesFixture, assertNativeRuntimeRootGuards, windowsControllerConfig, psQuote,
  runPowerShell, runPowerShellOk, extractBlock } = require("./common/local-native-windows");
const { revision, hostSources, recipeFiles, windowsComgrSdkPlan, verifyWindowsDeviceResources,
  verifyIntelCompilerIdentity: verifyIntelCompilerIdentity_1, verifyNativeIntelCompilerIdentity,
  verifyNativeClangIdentity, verifyNativeLibrarianIdentity, auditBc2hCompileCommands, verifyComgrCache,
  auditComgrCompileCommands, comgrArchive, auditComgrArchiveMembers, nativeRuntimeInputs, cleanEnvironment,
  canonicalNativeClang } = require("../scripts/build-native-windows-comgr-sdk");
const { windowsStaticSdkPlan } = require("../scripts/build-native-windows-sdk");
const { scriptPath, readScript, buildHelper, buildWorkers, copyBuildScripts, assertFiles, assertNoStaging,
  windowsTest, runBuild, assertBefore } = require("./common/logic-win-scripts");

const upstreamDirs = [ "llvm", "clang", "lld", "cmake", "third-party", "libunwind/include" ];
const defaultTools = { cmake: "/usr/bin/cmake", ninja: "/usr/bin/ninja" };

const archives = {
  LLVMAMDGPUCodeGen: "llvm/lib/Target/AMDGPU", LLVMNVPTXCodeGen: "llvm/lib/Target/NVPTX",
  LLVMX86CodeGen: "llvm/lib/Target/X86", clangSema: "clang/lib/Sema", lldELF: "lld/lib/ELF",
};

function fixture(t) {
  const f = sdkFixture(t, "mom-windows-llvm21-sdk-");
  return { ...f, archive: f.at("llvm-project-21.1.8.src.tar.xz"), output: f.at("output with spaces") };
}

// Exercise both the project root model and the LLVM subdirectory model with sibling projects.
function writeFileApi(source, build, subproject = false) {
  const base = subproject ? path.join(source, "llvm") : source;
  const reply = path.join(build, ".cmake/api/v1/reply");
  const targets = Object.entries(archives).map(([ name, src ]) => [ name, src, `lib/${name}.lib`, "STATIC_LIBRARY" ]);
  if (subproject) { targets.push([ "clang", "clang/tools/driver", "bin/clang.exe", "EXECUTABLE" ]); }
  writeCodeModel(base, build, targets.map(([ name, src, artifact, type ], idx) => {
    const jsonFile = `target-${idx}.json`, relative = path.relative(base, path.join(source, src));
    writeJson(path.join(reply, jsonFile), {
      name, type, paths: { source: relative, build: `target-${idx}` }, artifacts: [{ path: artifact }], sources: [],
    });
    return { id: `${name}:${type}`, jsonFile };
  }));
  return reply;
}

test.describe("Original Windows LLVM 21 host SDK producer", { skip: process.platform !== "linux" && "Linux cross-build recipe" }, () => {
  test("validates consumed LLVM tools/SDK roots and plans static MinSizeRel Intel/COFF with safe bracket quoting", t => {
    const f = fixture(t), { minimal } = f;
    const plan = config => windowsLlvmSdkPlan(config, f.archive, f.output, defaultTools, 4);
    const fullPlan = plan(f.descriptor);
    assert.deepEqual(plan(minimal), fullPlan);
    assert.deepEqual(plan({ ...f.descriptor, application: { core: f.at("cpu-core.lib") }}), fullPlan);
    assert.deepEqual(validateWindowsLlvmSdkConfig(minimal), minimal);

    assertThrowsEach(field => { const bad = structuredClone(minimal); delete bad.tools[field]; return validateWindowsLlvmSdkConfig(bad); },
      [ "clangCl", "lldLink", "llvmNm", "clangResourceInclude" ], /absolute tool/);
    assertThrowsEach(field => { const bad = structuredClone(minimal); delete bad.windowsSdk[field]; return validateWindowsLlvmSdkConfig(bad); },
      [ "overlay", "sourceRoot", "includeRoots", "libraryRoots", "msvcLibraries", "ucrtLibraries", "importLibraries" ],
      /Windows SDK|MSVC libraries|UCRT libraries/);

    assert.deepEqual(fullPlan.configure.filter(a => a.startsWith("-DCMAKE_BUILD_TYPE=")), [ "-DCMAKE_BUILD_TYPE=MinSizeRel" ]);
    assert.equal(fullPlan.archiveSha256, archiveSha256);
    assertCrossPlan(f, fullPlan);
    assert.equal(fullPlan.compilerTools.CMAKE_LINKER, f.descriptor.tools.lldLink);
    assert.equal(Object.hasOwn(fullPlan.nativeTools, "llvm-mt") || Object.hasOwn(fullPlan.compilerTools, "CMAKE_MT"), false);
    assertIncludes(fullPlan.configure, [ "-DLLVM_ENABLE_LIBXML2=OFF", "-DLLVM_TARGETS_TO_BUILD=AMDGPU;NVPTX;X86",
      "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + fullPlan.sourceOptionsFile ]);
    assert.doesNotMatch(fullPlan.configure.join(" "), /LLD_INCLUDE_TESTS|CLANG_ENABLE_REPL|LLVM_ENABLE_TERMINFO/);
    assert.doesNotMatch(fullPlan.toolchain, /CMAKE_MT|llvm-mt|CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY/);
    assert.ok(fullPlan.toolchain.includes(`[==[${f.descriptor.tools.clangCl}]==]`));
    const cFlags = fullPlan.toolchain.split("\n").find(l => l.startsWith("set(CMAKE_C_FLAGS_INIT "));
    assert.ok(cFlags?.startsWith("set(CMAKE_C_FLAGS_INIT [===[") && cFlags.endsWith("]===])"));
    assertIncludes(fullPlan.toolchain, [
      "/MT", "/EHsc", "/GR", "set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)",
      "CMAKE_INCLUDE_SYSTEM_FLAG_C [==[/external:I]==]", "CMAKE_INCLUDE_SYSTEM_FLAG_CXX [==[/external:I]==]",
      "set(CMAKE_ASM_MASM_FLAGS [==[/nologo --m64]==] CACHE STRING [==[]==] FORCE)",
      "set(CMAKE_C_COMPILER_TARGET [==[x86_64-pc-windows-msvc]==]", "set(CMAKE_CXX_COMPILER_TARGET [==[x86_64-pc-windows-msvc]==]",
    ]);
    assertIncludes(fullPlan.ruleOverrideText, [
      "set(CMAKE_INCLUDE_SYSTEM_FLAG_C /external:I)", "set(CMAKE_INCLUDE_SYSTEM_FLAG_CXX /external:I)",
      "set(CMAKE_C_STANDARD_LIBRARIES_INIT ", "set(CMAKE_CXX_STANDARD_LIBRARIES_INIT ", f.descriptor.windowsSdk.importLibraries[0],
    ]);
    assert.deepEqual(fullPlan.phases, buildPhases);
    assert.equal(fullPlan.sourceOptionsFile, path.join(f.output, "llvm-host-source-options.cmake"));
    assertMatches(fullPlan.sourceOptionsText, [
      /cmake_language\(DEFER CALL _mom_llvm_amdgpulibcalls_host_option\)/, /APPEND PROPERTY COMPILE_OPTIONS \[\[-fno-builtin\]\]/,
    ]);
    assert.ok(fullPlan.sourceOptionsText.includes(`[[${path.join(fullPlan.source, "llvm/lib/Target/AMDGPU/AMDGPULibCalls.cpp")}]]`));

  });

  test("verifies AMDGPULibCalls compile option, libunwind source/archive bounds, File API targets, and phases", t => {
    const f = fixture(t), source = f.at("upstream"), build = mkdir(f.at("build"));
    const target = writeFile(path.join(source, "llvm/lib/Target/AMDGPU/AMDGPULibCalls.cpp"), "int target();\n");
    const other = writeFile(path.join(source, "llvm/lib/Target/AMDGPU/AMDGPULibCallsTest.cpp"), "int other();\n");
    const database = path.join(build, "compile_commands.json");
    const rows = [{ directory: build, file: target, arguments: [ "icx", target ]}, { directory: build, file: other, arguments: [ "icx", other ]}];
    writeJson(database, rows);
    assert.throws(() => verifyWindowsLlvmCompileCommands(build, source), /exactly one host-only -fno-builtin option/);
    rows[0].arguments.push("-fno-builtin");
    writeJson(database, rows);
    assert.deepEqual(verifyWindowsLlvmCompileCommands(build, source), {
      hostSourceFlag: { path: target, flag: "-fno-builtin", compileCommands: 2 },
      compileCommands: { path: database, sha256: fileHash(database), count: 2 },
    });
    fs.appendFileSync(database, " ".repeat(8 << 20));
    assert.equal(verifyWindowsLlvmCompileCommands(build, source).compileCommands.sha256, fileHash(database));
    rows[1].arguments.push("-fno-builtin");
    writeJson(database, rows);
    assert.throws(() => verifyWindowsLlvmCompileCommands(build, source), /escaped the AMDGPULibCalls.cpp source row/);
    writeJson(database, [ rows[0], { ...rows[0] }]);
    assert.throws(() => verifyWindowsLlvmCompileCommands(build, source), /exactly one AMDGPULibCalls.cpp/);

    for (const name of upstreamDirs) { writeFile(path.join(source, name, "input.txt"), name + " source\n"); }
    const compactUnwind = writeFile(path.join(source, "libunwind/include/mach-o/compact_unwind_encoding.h"), "pinned libunwind header\n");
    writeFile(path.join(source, "LICENSE.TXT"), "upstream license\n");
    const beforeSnap = llvmSourceSnapshot(source);
    writeFile(compactUnwind, "changed pinned libunwind header\n");
    assert.notEqual(llvmSourceSnapshot(source).sha256, beforeSnap.sha256);

    const catalogRoot = f.at("llvm-project-21.1.8.src"), catalogTar = f.at("catalog.tar");
    for (const name of upstreamDirs) { mkdir(path.join(catalogRoot, name)); }
    writeFile(path.join(catalogRoot, "LICENSE.TXT"), "upstream license\n");
    const pack = () => expectRun("/usr/bin/tar", [ "-cf", catalogTar, "--directory", f.root, path.basename(catalogRoot) ]);
    pack();
    assert.ok(verifyArchiveCatalog(catalogTar).members > 0);
    fs.rmSync(path.join(catalogRoot, "libunwind/include"), { recursive: true });
    pack();
    assert.throws(() => verifyArchiveCatalog(catalogTar), /omitted required source: libunwind\/include/);

    const apiSource = f.at("api-source"), apiBuild = f.at("api-build");
    for (const p of [ "llvm", "clang", "lld" ]) { mkdir(path.join(apiSource, p)); }
    const reply = writeFileApi(apiSource, apiBuild, true);
    const apiRows = llvmStaticArchiveTargets(apiBuild, apiSource);
    assert.equal(apiRows.length, 5);
    assert.deepEqual(new Set(apiRows.map(r => r.project)), new Set([ "llvm", "clang", "lld" ]));
    assert.equal(apiRows.find(r => r.name === "clangSema")?.sourceDirectory, path.join(apiSource, "clang/lib/Sema"));
    assert.equal(apiRows.some(r => r.name === "clang"), false);
    const extraIndex = writeJson(path.join(reply, "index-extra.json"), {});
    assert.throws(() => llvmStaticArchiveTargets(apiBuild, apiSource), /ambiguous LLVM 21 CMake File API index/);
    fs.unlinkSync(extraIndex);
    for (const [ targets, pattern ] of [
      [{}, /unexpected configuration set/ ],
      [[{ id: "test", jsonFile: "../outside.json" }], /Invalid LLVM CMake target reference/ ],
    ]) {
      writeCodeModel(path.join(apiSource, "llvm"), apiBuild, targets);
      assert.throws(() => llvmStaticArchiveTargets(apiBuild, apiSource), pattern);
    }

    writeFile(path.join(build, "build.ninja"), buildPhases.map(r => `build ${r.target}: phony\n`).join(""));
    assert.equal(verifyBuildPhases(build).phases.length, 6);
    assert.deepEqual(buildPhases.map(r => r.name), [ "llvm-amdgpu", "llvm-nvptx", "llvm-x86", "llvm-core", "clang", "lld" ]);
    assert.equal(buildPhases.find(r => r.name === "llvm-core")?.target, "llvm-libraries");
    writeFile(path.join(build, "build.ninja"), buildPhases.map(r => `build ${r.name === "llvm-core" ? "lib/all" : r.target}: phony\n`).join(""));
    assert.throws(() => verifyBuildPhases(build), /CMake omitted LLVM 21 phase target: llvm-libraries/);
  });

  test("verifies IntelLLVM compiler identity and audits Intel C++ and llvm-ml COFF commands", t => {
    const f = fixture(t), build = f.at("build"), { C, CXX: cxxFile } = writeCompilerIds(build, "3.29.6");
    assert.equal(Object.values(verifyIntelCompilerIdentity(build)).length, 2);
    writeFile(cxxFile, 'set(CMAKE_CXX_COMPILER_ID "Clang")\n');
    assert.throws(() => verifyIntelCompilerIdentity(build), /selected IntelLLVM driver/);
    for (const size of [ 0, (2 << 20) + 1 ]) {
      fs.truncateSync(cxxFile, size);
      assert.throws(() => verifyIntelCompilerIdentity(build), /Invalid or excessive build receipt/);
    }
    fs.unlinkSync(cxxFile);
    assert.throws(() => verifyIntelCompilerIdentity(build), /omitted its CXX compiler identity/);
    if (process.platform !== "win32") {
      fs.symlinkSync(C, cxxFile);
      assert.throws(() => verifyIntelCompilerIdentity(build), /not a regular in-tree file/);
    }

    const source = f.at("upstream"), cpp = writeFile(path.join(source, "llvm/lib/Support/Hash.cpp"), "int hash();\n");
    const asm = writeFile(path.join(source, "llvm/lib/Support/Hash-x86_64.asm"), "PUBLIC hash\n");
    const coff = Buffer.alloc(20);
    coff.writeUInt16LE(0x8664, 0);
    const cppObject = writeFile(path.join(build, "hash.obj"), coff), asmObject = writeFile(path.join(build, "hash-x86_64.obj"), coff);
    const compiler = f.descriptor.tools.clangCl, masm = f.at("llvm/llvm-ml");
    const quote = v => /\s/.test(v) ? `"${v}"` : v;
    const database = writeJson(path.join(build, "compile_commands.json"), [
      { directory: build, file: cpp, output: "hash.obj", command: [ compiler, "--target=x86_64-pc-windows-msvc", "/MT",
        "/external:I" + f.at("windows sdk/include"), "/EHsc", "/GR", "/c", cpp, "-o", cppObject ].map(quote).join(" ") },
      { directory: build, file: asm, output: "hash-x86_64.obj", command: [ masm, "--m64", "-c", asm, "-Fo", asmObject ].map(quote).join(" ") },
    ]);
    const audit = auditCompileCommands(database, compiler, build, source, [ cppObject, asmObject ]);
    assert.deepEqual(audit.missing, []);
    assert.equal(audit.commands[cppObject]?.language, "CXX");
    assert.equal(audit.commands[asmObject]?.language, "ASM_MASM");
    assert.equal(audit.objects[0]?.compilerIdentity, "IntelLLVM");
    assert.match(audit.objects[0]?.abiSha256 || "", /^[0-9a-f]{64}$/);
    assert.equal(audit.sha256, fileHash(database));
    t.mock.method(fs, "realpathSync", file => { t.mock.restoreAll(); fs.appendFileSync(database, " "); return fs.realpathSync(file); });
    assert.equal(auditCompileCommands(database, compiler, build, source).sha256, audit.sha256);
    assert.notEqual(fileHash(database), audit.sha256);
  });

  fixtureTest("keeps configured receipts immutable, audits complete six-phase checkpoints, and refuses missing evidence", fixture, (emptyF, t) => {
    mkdir(emptyF.output, 0o700);
    writeJson(path.join(emptyF.output, "result.json"), { version: 1, stage: "configured", buildOnly: true, executed: false, publicationQualified: false });
    assert.throws(() => verifyWindowsLlvmAdmission(emptyF.output, { MOM_AOT_BUILD_ONLY: "1" }), /configured receipt is missing its plan/);
    assert.ok(!fs.existsSync(path.join(emptyF.output, "admitted.json")) && !fs.existsSync(path.join(emptyF.output, "admitted-objects.json")));

    const f = fixture(t), output = f.output;
    const cmake = writeFile(f.at("fake-cmake"), String.raw`#!/bin/sh
mkdir -p "$2/lib"
for n in ${Object.keys(archives).join(" ")}; do
  printf "archive\n" > "$2/lib/$n.lib"
done
printf "%s\n" "$4" > "$2/phase.stamp"
`, 0o700);
    const ninja = writeFile(f.at("fake-ninja")), archive = writeFile(f.archive);
    const descriptorFile = writeJson(f.at("descriptor.json"), f.descriptor);
    for (const dir of f.descriptor.windowsSdk.libraryRoots) { mkdir(dir); }
    for (const file of [
      f.descriptor.tools.clangCl, f.descriptor.tools.lldLink, f.descriptor.tools.llvmNm, f.descriptor.tools.llvmReadobj,
      ...[ "llvm-lib", "llvm-ranlib", "llvm-rc", "llvm-ml", "llvm-tblgen", "clang-tblgen" ].map(n => path.join(path.dirname(f.descriptor.tools.llvmNm), n)),
      ...f.descriptor.windowsSdk.msvcLibraries, ...f.descriptor.windowsSdk.ucrtLibraries, ...f.descriptor.windowsSdk.importLibraries,
      path.join(f.descriptor.tools.clangResourceInclude, "stddef.h"), f.header,
    ]) { writeFile(file); }

    const tools = { cmake, ninja }, plan = windowsLlvmSdkPlan(f.descriptor, archive, output, tools, 1);
    const savedPlan = { descriptorFile, archive, source: plan.source, output, tools, jobs: 1,
      sourceOptionsFile: plan.sourceOptionsFile, sourceOptionsText: plan.sourceOptionsText };
    mkdir(output, 0o700);
    mkdir(plan.source, 0o700);
    for (const name of upstreamDirs) { mkdir(path.join(plan.source, name)); }
    writeFile(path.join(plan.source, "LICENSE.TXT"));
    const amdgpulibCalls = writeFile(path.join(plan.source, "llvm/lib/Target/AMDGPU/AMDGPULibCalls.cpp"), "int calls();\n");
    const amdgpulibOther = writeFile(path.join(plan.source, "llvm/lib/Target/AMDGPU/AMDGPULibCallsOther.cpp"), "int other();\n");

    const build = mkdir(plan.build, 0o700);
    writeFile(path.join(build, "build.ninja"));
    writeFile(path.join(build, "CMakeFiles/rules.ninja"));
    writeCompilerIds(build, "3.29.6");
    const compileDb = writeJson(path.join(build, "compile_commands.json"), [
      { directory: build, file: amdgpulibCalls, arguments: [ f.descriptor.tools.clangCl, "-fno-builtin", amdgpulibCalls ]},
      { directory: build, file: amdgpulibOther, arguments: [ f.descriptor.tools.clangCl, amdgpulibOther ]},
    ]);
    const cache = cacheText({
      ...plan.compilerTools, CMAKE_MAKE_PROGRAM: ninja,
      CMAKE_ASM_MASM_COMPILER: plan.nativeTools["llvm-ml"], CMAKE_BUILD_TYPE: "MinSizeRel",
      CMAKE_PROJECT_TOP_LEVEL_INCLUDES: plan.sourceOptionsFile,
      CMAKE_ASM_MASM_FLAGS: "/nologo --m64",
      LLVM_ENABLE_PROJECTS: "clang;lld", LLVM_TARGETS_TO_BUILD: "AMDGPU;NVPTX;X86", LLVM_ENABLE_EH: "ON", LLVM_ENABLE_RTTI: "ON",
      LLVM_ENABLE_PLUGINS: "OFF", LLVM_BUILD_TOOLS: "OFF", CLANG_BUILD_TOOLS: "OFF", LLD_BUILD_TOOLS: "OFF", BUILD_SHARED_LIBS: "OFF",
      LLVM_BUILD_LLVM_DYLIB: "OFF", LLVM_BUILD_LLVM_C_DYLIB: "OFF", LLVM_LINK_LLVM_DYLIB: "OFF", LIBCLANG_BUILD_STATIC: "ON",
    });
    const cacheFile = path.join(build, "CMakeCache.txt");
    writeFile(cacheFile, cache.replace(/^CMAKE_ASM_MASM_FLAGS:STRING=.*\n/m, ""));
    assert.throws(() => verifyCMakeCache(build, plan), /CMAKE_ASM_MASM_FLAGS/);
    writeFile(cacheFile, cache);
    assert.equal(verifyCMakeCache(build, plan), cacheFile);

    writeFileApi(plan.source, build);
    const targets = llvmStaticArchiveTargets(build, plan.source), sourceState = llvmSourceSnapshot(plan.source);
    const catalog = { members: 1, sha256: sha256("fixture archive catalog") };
    const configuredInputs = windowsLlvmConfiguredInputFiles(descriptorFile, archive, plan), planFile = configuredInputs.generated.plan;
    writeJson(planFile, savedPlan);
    fs.copyFileSync(archive, configuredInputs.generated.archiveCopy);
    writeFile(configuredInputs.generated.overlay, plan.overlayText);
    writeFile(configuredInputs.generated.ruleOverride, plan.ruleOverrideText);
    writeFile(configuredInputs.generated.toolchainFile, plan.toolchain);
    writeFile(configuredInputs.generated.sourceOptionsFile, plan.sourceOptionsText);
    const fingerprints = { ...buildFileInputs(configuredInputs.base), ...buildFileInputs(Object.values(configuredInputs.generated)) };
    const producerSnapshotFile = path.join(output, "producer-snapshot.js");
    fs.copyFileSync(path.join(repo, "scripts/build-native-windows-llvm-sdk.js"), producerSnapshotFile);
    const recipeSha256 = sha256(JSON.stringify({
      configure: plan.configure, toolchain: plan.toolchain, rules: plan.ruleOverrideText, overlay: plan.overlayText,
      sourceOptionsFile: plan.sourceOptionsFile, sourceOptionsText: plan.sourceOptionsText, sourceState, catalog,
    }));
    const sourceOptions = { path: plan.sourceOptionsFile, sha256: fileHash(plan.sourceOptionsFile) };
    const hostSourceFlag = { path: amdgpulibCalls, flag: "-fno-builtin", compileCommands: 2 };
    const receiptFile = writeJson(path.join(output, "result.json"), {
      version: 1, role: plan.role, runId: "fixture-build-run", stage: "configured", plan: savedPlan, planSha256: fileHash(planFile),
      sourceState, catalog, fingerprints, recipeSha256, configure: plan.configure,
      producerSnapshot: { path: producerSnapshotFile, sha256: fileHash(producerSnapshotFile) },
      sourceOptions, hostSourceFlag, buildOnly: true, compiled: false, executed: false, publicationQualified: false,
      targets, phases: buildPhases, outputs: llvmBuildOutputs(build), configuredFiles: windowsLlvmConfiguredFiles(plan),
      compileCommandsSha256: fileHash(compileDb),
    });
    const configuredBytes = fs.readFileSync(receiptFile, "utf8"), buildEnv = { MOM_AOT_BUILD_ONLY: "1", PATH: process.env["PATH"] };

    for (const phase of buildPhases) { buildWindowsLlvmSdk(output, phase.name, buildEnv); }
    assert.equal(fs.readFileSync(receiptFile, "utf8"), configuredBytes);
    const state = readJson(path.join(output, "build-state.json")), currentFile = path.join(output, "result-current.json"), current = readJson(currentFile);
    assert.equal(state.stage, "built");
    assert.equal(state.completedPhases.length, 6);
    assertFields(current, {
      role: "windows-llvm21-current-result", sourceOptions, hostSourceFlag,
      originalReceipt: { path: receiptFile, sha256: fileHash(receiptFile) },
    });
    assert.equal(current.phaseProofs.length, 6);
    assert.ok(current.buildOnly && !current.executed && !current.publicationQualified);
    assert.throws(() => verifyWindowsLlvmAdmission(output, buildEnv), /configured static target graph changed/);

    const currentBytes = fs.readFileSync(currentFile, "utf8");
    writeJson(currentFile, { ...current, inputs: { ...current.inputs, [path.join(output, "unselected-input")]: "a".repeat(64) }});
    assert.throws(() => auditWindowsLlvmAdmission(output, buildEnv), /selected source or tool input changed/);
    fs.writeFileSync(currentFile, currentBytes);
    fs.rmSync(currentFile);
    assert.throws(() => auditWindowsLlvmAdmission(output, buildEnv), /configured static target graph changed/);
    assert.ok(fs.existsSync(currentFile) && !fs.existsSync(path.join(output, "admitted.json")));
    assert.equal(fs.readFileSync(receiptFile, "utf8"), configuredBytes);
  });
});

test.describe("Windows LLVM same-workflow output handoffs", () => {
  const outputFixture = t => {
    const root = tempDir(t, "mom-llvm-outputs-"), file = writeFile(path.join(root, "object.obj"), "original");
    return { root, file };
  };

  fixtureTest("binds generated objects to mode, bytes, membership and non-traversed symlinks", outputFixture, (f, t) => {
    assert.deepEqual(llvmBuildOutputs(f.root), {
      "object.obj": `mode:${(fs.statSync(f.file).mode & 0o777).toString(8)}:sha256:${fileHash(f.file)}`,
    });
    if (process.platform !== "win32") {
      fs.chmodSync(f.file, 0o755);
      const execOut = llvmBuildOutputs(f.root);
      fs.chmodSync(f.file, 0o644);
      assert.notDeepEqual(llvmBuildOutputs(f.root), execOut);
    }
    const old = llvmBuildOutputs(f.root), stat = fs.statSync(f.file);
    writeFile(f.file, "modified");
    fs.utimesSync(f.file, stat.atime, stat.mtime);
    assert.notDeepEqual(llvmBuildOutputs(f.root), old);

    const beforeAdd = llvmBuildOutputs(f.root);
    writeFile(path.join(f.root, "lib/a.lib"), "archive");
    const withBoth = llvmBuildOutputs(f.root);
    assert.notDeepEqual(withBoth, beforeAdd);
    assert.deepEqual(Object.keys(withBoth), [ "lib/a.lib", "object.obj" ]);
    fs.unlinkSync(f.file);
    assert.notDeepEqual(llvmBuildOutputs(f.root), withBoth);

    const outside = tempDir(t, "mom-llvm-outside-");
    writeFile(path.join(outside, "unrelated"), "secret");
    if (trySymlink(path.join(f.root, "alias"), outside, "dir")) {
      const linked = llvmBuildOutputs(f.root);
      assert.equal(linked["alias"], "link:" + outside);
      assert.equal(Object.hasOwn(linked, "alias/unrelated"), false);
    }
  });

  fixtureTest("rejects non-directories, empty roots, excessive nesting and control-character filenames", outputFixture, (f, t) => {
    assertThrowsEach(llvmBuildOutputs, [
      [ "relative", /real absolute/ ],
      [ f.file, /real absolute/ ],
    ]);
    fs.unlinkSync(f.file);
    assert.throws(() => llvmBuildOutputs(f.root), /empty/);

    const deep = outputFixture(t);
    mkdir(path.join(deep.root, ...Array(34).fill("nested")));
    assert.throws(() => llvmBuildOutputs(deep.root), /nesting/);

    if (process.platform !== "win32") {
      const bad = outputFixture(t);
      writeFile(path.join(bad.root, "bad\nname"), "bad");
      assert.throws(() => llvmBuildOutputs(bad.root), /bounds/);
    }
  });
});

const cmakeVar = name => [ "$", "{", name, "}" ].join("");

function fixture_1(t) {
  const f = sdkFixture(t, "mom-windows-comgr-"), { at, descriptor } = f;
  for (const dir of [ ...descriptor.windowsSdk.libraryRoots, descriptor.tools.clangResourceInclude ]) { mkdir(dir); }
  writeFile(f.header, "fixture header\n");
  const descriptorFile = writeJson(at("windows-descriptor.json"), descriptor);
  const input = {
    source: at("rocm llvm git"), descriptorFile, descriptor, targetLlvm: at("windows llvm output"),
    nativeLlvm: at("native llvm 21"), hostCompiler: at("Intel 2026.2/bin/icx"),
    deviceReceipt: at("windows resources/result.json"), deviceInstall: at("windows resources/install"),
    output: at("new comgr output"), jobs: 2, tools: { cmake: "/tools/cmake", ninja: "/tools/ninja" },
  };
  return { ...f, input };
}

function pchPatchFixture(t, patch) {
  const root = tempDir(t, "mom-comgr-pch-patch-"), source = path.join(root, "source"), project = mkdir(path.join(root, "project"));
  const pchRule = path.join(source, "amd/comgr/cmake/opencl_pch.cmake"), patchFile = path.join(root, "cross-tools-pch.patch");
  const targetClang = writeFile(path.join(root, "Windows LLVM 21/bin/clang.exe"), "target clang fixture\n");
  const nativeClang = writeFile(path.join(root, "native LLVM 21/bin/clang"), "native clang fixture\n");
  const resourceDir = path.join(root, "native LLVM 21/lib/clang/21");
  const header = writeFile(path.join(resourceDir, "include/opencl-c.h"), "OpenCL header fixture\n");
  writeFile(path.join(resourceDir, "include/opencl-c-base.h"), "OpenCL base fixture\n");
  writeFile(pchRule, [
    "function(generate_pch version)",
    `  add_custom_command(OUTPUT ${cmakeVar("CMAKE_CURRENT_BINARY_DIR")}/opencl${cmakeVar("version")}-c.pch`,
    "    COMMAND $<TARGET_FILE:clang> -cc1 -x cl-header -triple amdgcn-amd-amdhsa",
    `    -Werror -O3 -Dcl_khr_fp64 -Dcl_khr_fp16 -DNDEBUG -cl-std=CL${cmakeVar("version")}`,
    `      -emit-pch -o ${cmakeVar("CMAKE_CURRENT_BINARY_DIR")}/opencl${cmakeVar("version")}-c.pch`,
    `      < ${cmakeVar("OPENCL_C_H")}`,
    `    DEPENDS clang ${cmakeVar("OPENCL_C_H")} ${cmakeVar("clang_resource_headers_gen")}`,
    `    COMMENT "Generating opencl${cmakeVar("version")}-c.pch")`,
    `  add_custom_target(opencl${cmakeVar("version")}-c.pch_target ALL`,
    `    DEPENDS ${cmakeVar("CMAKE_CURRENT_BINARY_DIR")}/opencl${cmakeVar("version")}-c.pch)`,
    "endfunction()", "generate_pch(1.2)", "generate_pch(2.0)", "",
  ].join("\n"));
  const start = patch.indexOf("diff --git a/amd/comgr/cmake/opencl_pch.cmake");
  assert.ok(start >= 0);
  writeFile(patchFile, patch.slice(start));
  for (const args of [[ "apply", "--check", patchFile ], [ "apply", patchFile ]]) {
    expectRun("/usr/bin/git", args, { cwd: source });
  }
  writeFile(path.join(project, "CMakeLists.txt"), [
    "cmake_minimum_required(VERSION 3.20)", "project(comgr_pch_patch_fixture LANGUAGES NONE)",
    `message(STATUS "PCH_FIXTURE_CROSSCOMPILING=${cmakeVar("CMAKE_CROSSCOMPILING")}")`,
    "add_executable(clang IMPORTED GLOBAL)", `set_property(TARGET clang PROPERTY IMPORTED_LOCATION "${cmakeVar("PCH_TARGET_CLANG")}")`,
    `set(OPENCL_C_H "${cmakeVar("COMGR_OPENCL_C_HEADER")}")`, `include("${cmakeVar("PCH_RULE")}")`, "",
  ].join("\n"));
  return { root, project, targetClang, nativeClang, resourceDir, header, pchRule };
}

function configurePchFixture(f, build, cross) {
  return spawnSync("cmake", [
    "-S", f.project, "-B", build, "-G", "Ninja", "-DPCH_TARGET_CLANG=" + f.targetClang, "-DPCH_RULE=" + f.pchRule,
    "-DCOMGR_OPENCL_C_HEADER=" + f.header, "-DCOMGR_NATIVE_CLANG_EXECUTABLE=" + f.nativeClang,
    "-DCOMGR_NATIVE_CLANG_RESOURCE_DIR=" + f.resourceDir, ...(cross ? [ "-DCMAKE_SYSTEM_NAME=Windows" ] : []),
  ], { encoding: "utf8" });
}

test.describe("Original Windows COMGR static SDK producer", { skip: process.platform !== "linux" && "Linux Windows cross-build plan" }, () => {
  test("plans from thin/full descriptors, supports admitted LLVM cache layouts, and pins static Intel/LLVM 21 settings", t => {
    assert.equal(typeof verifyWindowsLlvmAdmission, "function");
    assert.ok(!recipeFiles.includes("scripts/build-native-windows-acpp-sdk.js"));
    const f = fixture_1(t), { minimal: thin } = f;
    assert.deepEqual(Object.keys(thin).sort(), [ "tools", "version", "windowsSdk" ]);
    const thinPlan = windowsComgrSdkPlan({ ...f.input, descriptor: thin }), plan = windowsComgrSdkPlan(f.input);
    assertFields(thinPlan, { configure: plan.configure, definitions: plan.definitions });
    assert.throws(() => windowsComgrSdkPlan({ ...f.input, descriptor: { ...thin, tools: { ...thin.tools, lldLink: undefined }}}), /tool lldLink/);
    assert.throws(() => windowsComgrSdkPlan({ ...f.input, descriptor: { ...thin, windowsSdk: { ...thin.windowsSdk, libraryRoots: []}}}), /Windows SDK library roots/);

    const packageDirs = build => Object.fromEntries([ "LLVM", "Clang", "LLD" ].map(name =>
      [ name + "_DIR", path.join(build, "lib/cmake", name.toLowerCase()) ]));
    const layout = { source: f.at("original-cache/source"), build: f.at("original-cache/build") };
    const cachedPlan = windowsComgrSdkPlan(f.input, layout);
    assertFields(cachedPlan, {
      targetLlvm: f.input.targetLlvm, targetLlvmSource: layout.source, targetLlvmBuild: layout.build,
    });
    assertFields(cachedPlan.definitions, packageDirs(layout.build));
    assert.ok(cachedPlan.configure.includes("-DLLVM_DIR=" + packageDirs(layout.build).LLVM_DIR));
    assertProperties(plan, { targetLlvmBuild: path.join(f.input.targetLlvm, "build"), revision });
    assert.deepEqual(plan.patches, [ "runtime/rocm-comgr-llvm21.patch", "runtime/rocm-comgr-resources.patch", "runtime/rocm-comgr-cross-tools.patch" ]);
    assertCrossPlan(f, plan, {
      rules: 'set(CMAKE_C_COMPILER_ID "IntelLLVM")\nset(CMAKE_CXX_COMPILER_ID "IntelLLVM")\n' + plan.ruleOverrideText,
    });
    assert.ok(plan.hostConfigure.includes("-DCMAKE_C_COMPILER=" + f.input.hostCompiler));
    assert.deepEqual(plan.nativeRuntimeRoots, [ path.join(f.input.nativeLlvm, "lib") ]);
    assert.ok(!plan.runtimeLibraryRoots.includes("/opt/ubuntu24-libs"));
    assert.equal(plan.nativeClangResourceDir, path.join(f.input.nativeLlvm, "lib/clang/21"));
    assert.equal(plan.openclHeader, path.join(plan.nativeClangResourceDir, "include/opencl-c.h"));
    assert.equal(plan.openclBaseHeader, path.join(plan.nativeClangResourceDir, "include/opencl-c-base.h"));
    assert.notEqual(plan.openclHeader, path.join(f.descriptor.tools.clangResourceInclude, "opencl-c.h"));
    assertFields(plan.definitions, {
      COMGR_BC2H_EXECUTABLE: path.join(plan.hostBuild, "bc2h"), COMGR_BUILD_SHARED_LIBS: "OFF", COMGR_EMBEDDED_RESOURCES: "ON",
      ...packageDirs(path.join(f.input.targetLlvm, "build")), AMDDeviceLibs_DIR: path.join(f.input.deviceInstall, "lib/cmake/AMDDeviceLibs"),
      COMGR_NATIVE_CLANG_EXECUTABLE: path.join(f.input.nativeLlvm, "bin/clang"), COMGR_NATIVE_CLANG_RESOURCE_DIR: plan.nativeClangResourceDir,
      COMGR_OPENCL_C_HEADER: plan.openclHeader, CMAKE_TRY_COMPILE_CONFIGURATION: "Release",
    });
    assert.match(plan.ruleOverrideText, /set\(CMAKE_C_FLAGS_RELEASE_INIT \[==\[\/O2 \/DNDEBUG\]==\]\)[\s\S]*set\(CMAKE_CXX_FLAGS_RELEASE_INIT \[==\[\/O2 \/DNDEBUG\]==\]\)/);
    assertMatches(plan.toolchain, [
      /CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY/, /CMAKE_MSVC_RUNTIME_LIBRARY/,
      /CMAKE_INCLUDE_SYSTEM_FLAG_C .*external:I/, /CMAKE_INCLUDE_SYSTEM_FLAG_CXX .*external:I/,
      /-nostdinc/, /"\/MT"/, /"\/EHsc"/, /"\/GR"/,
    ]);
    assert.match(plan.hostProjectText, /cmake\/bc2h\.cmake/);
    assert.doesNotMatch(plan.toolchain, /CROSSCOMPILING_EMULATOR/);
    assert.equal(hostSources.length, 18);

  });

  test("pins /usr/bin/git and disables replacement refs even when PATH is shadowed", t => {
    const f = fixture_1(t), plan = windowsComgrSdkPlan(f.input), marker = f.at("shadow-git-ran");
    assert.equal(plan.git, "/usr/bin/git");
    assert.equal(plan.archiveCommand[0], plan.git);
    assert.ok(plan.applyCommands.every(cmd => cmd[0] === plan.git));

    const source = f.at("replace-ref-repository");
    const { revision: original, runGit, env: setupEnv } = initGitRepo(source, { "amd/comgr/source.txt": "original source\n" }, { git: plan.git });
    writeFile(path.join(source, "amd/comgr/source.txt"), "replacement source\n");
    runGit([ "-C", source, "commit", "--quiet", "-am", "replacement" ]);
    runGit([ "-C", source, "replace", original, runGit([ "-C", source, "rev-parse", "HEAD" ]) ]);

    writeFile(path.join(plan.nativeBin, "git"), `#!/bin/sh\nprintf used > ${JSON.stringify(marker)}\nexit 97\n`, 0o755);
    const env = cleanEnvironment({}, plan, plan.nativeBin);
    assert.equal(env["GIT_NO_REPLACE_OBJECTS"], "1");
    assert.equal((env["PATH"] || "").split(path.delimiter)[0], plan.nativeBin);
    assert.equal(spawnSync("git", [ "--version" ], { encoding: "utf8", env }).status, 97);
    assert.equal(fs.existsSync(marker), true);
    fs.unlinkSync(marker);

    const unprotected = { ...setupEnv };
    delete unprotected["GIT_NO_REPLACE_OBJECTS"];
    for (const [ name, environment, expected ] of [
      [ "replacement", unprotected, "replacement source\n" ], [ "pinned", env, "original source\n" ],
    ]) {
      const archive = f.at(name + ".tar"), args = plan.archiveCommand.slice(1);
      args[args.indexOf("-C") + 1] = source;
      args[args.length - 1] = original + ":amd/comgr";
      args[args.indexOf("--output=" + plan.archive)] = "--output=" + archive;
      expectRun(plan.git, args, { cwd: repo, env: environment });
      expectRun("/usr/bin/tar", [ "-xOf", archive, "amd/comgr/source.txt" ], { stdout: expected });
    }
    assert.equal(fs.existsSync(marker), false);
  });

  test("validates native runtime libraries, llvm-lib/llvm-ar byte identity, and native Clang 21 identity/aliases", t => {
    const f = fixture_1(t), plan = windowsComgrSdkPlan(f.input), env = cleanEnvironment({ LD_LIBRARY_PATH: "/attacker/loader" }, plan, plan.nativeBin);
    assert.equal(env["LD_LIBRARY_PATH"], plan.runtimeLibraryRoots.join(path.delimiter));
    assert.ok(!env["LD_LIBRARY_PATH"].includes("/opt/ubuntu24-libs") && !env["LD_LIBRARY_PATH"].includes("/attacker/loader"));

    const readRuntime = (...nativeRuntimeRoots) => nativeRuntimeInputs({ ...plan, nativeRuntimeRoots });
    assertNativeRuntimeRootGuards(f.root, f.at("runtime"), readRuntime);

    const empty = mkdir(f.at("empty-runtime")), sdk = mkdir(f.at("empty-sdk-lib")), sdkAlias = f.at("empty-sdk-alias");
    fs.symlinkSync("missing.so", path.join(empty, "liboptional-alias.so"));
    assert.throws(() => readRuntime(empty), /no available shared libraries/);
    assert.deepEqual(readRuntime(sdk), []);
    fs.symlinkSync(sdk, sdkAlias);
    assert.throws(() => readRuntime(sdkAlias), /canonical directory/);
    assert.throws(() => readRuntime(), /runtime roots are empty/);

    assert.equal(plan.nativeQueries["llvm-lib"], undefined);
    assert.deepEqual(plan.nativeQueries["llvm-ar"], [ plan.native["llvm-ar"], [ "--version" ]]);
    const llvmLib = writeFile(f.at("lib-tools/llvm-lib"), "pinned llvm-ar bytes");
    const llvmAr = writeFile(f.at("lib-tools/llvm-ar"), "pinned llvm-ar bytes");
    const arVer = "Ubuntu LLVM version 21.1.8\n  Optimized build.\n";
    assert.deepEqual(verifyNativeLibrarianIdentity(llvmLib, llvmAr, arVer), { version: arVer, sha256: fileHash(llvmAr) });
    writeFile(llvmLib, "different archive tool bytes");
    assert.throws(() => verifyNativeLibrarianIdentity(llvmLib, llvmAr, arVer), /byte-identical/);
    assert.throws(() => verifyNativeLibrarianIdentity(llvmLib, llvmAr, "LLVM version 20.1.0"), /version-checked LLVM 21\.1\.8/);

    const validClang = "Ubuntu clang version 21.1.8 (test build)";
    assert.deepEqual(verifyNativeClangIdentity(validClang, plan.nativeClangResourceDir, plan),
      { version: "21.1.8", resourceDir: plan.nativeClangResourceDir });
    assertThrowsEach(ver => verifyNativeClangIdentity(ver, plan.nativeClangResourceDir, plan),
      [ "Ubuntu clang version 20.1.0", "Intel(R) clang version 23.0.1", "clang version 21.2.0" ], /LLVM 21\.1\.8/);
    assert.throws(() => verifyNativeClangIdentity(validClang, "./lib/clang/21", plan), /resource directory/);

    const aliasBase = tempDir(t, "mom-native-clang-alias-");
    const prepare = (name, aliasTarget, kind = "regular", mode = 0o755) => {
      const selectedRoot = path.join(aliasBase, name), bin = mkdir(path.join(selectedRoot, "bin"));
      if (kind === "regular") { writeFile(path.join(bin, "clang-21"), "native clang fixture\n", mode); } else {
        writeFile(path.join(bin, "clang-real"), "native clang fixture\n", 0o755);
        fs.symlinkSync("clang-real", path.join(bin, "clang-21"));
      }
      if (aliasTarget === null) { writeFile(path.join(bin, "clang"), "native clang fixture\n", mode); } else {
        fs.symlinkSync(aliasTarget, path.join(bin, "clang"));
      }
      return { root: selectedRoot, clang: path.join(bin, "clang") };
    };
    const regular = prepare("regular", null), alias = prepare("alias", "clang-21");
    assert.equal(canonicalNativeClang(regular.clang, regular.root), regular.clang);
    assert.equal(canonicalNativeClang(alias.clang, alias.root), alias.clang);
    const outsideClang = writeFile(path.join(aliasBase, "outside/clang-21"), "outside compiler\n", 0o755);
    assertThrowsEach(([ name, target, kind ]) => { const bad = prepare(name, target, kind); return canonicalNativeClang(bad.clang, bad.root); }, [
      [ "relative-escape", "../../outside/clang-21", "regular" ],
      [ "absolute-escape", outsideClang, "regular" ],
      [ "wrong-name", "clang-22", "regular" ],
      [ "chained", "clang-21", "chain" ],
    ], /exact relative clang -> clang-21/);
    const nonExec = prepare("non-executable", "clang-21", "regular", 0o644);
    assert.throws(() => canonicalNativeClang(nonExec.clang, nonExec.root));
    const rootAlias = path.join(aliasBase, "root-alias");
    fs.symlinkSync(alias.root, rootAlias);
    assert.throws(() => canonicalNativeClang(path.join(rootAlias, "bin/clang"), rootAlias), /root is not canonical/);
  });

  test("verifies cross-tools patch and routes cross PCH generation through native LLVM 21 only", t => {
    const patch = fs.readFileSync(path.join(repo, "runtime/rocm-comgr-cross-tools.patch"), "utf8");
    assertMatches(patch, [
      /^@@ -25,7 \+25,17 @@$/m, /if\(CMAKE_CROSSCOMPILING\)/, /NOT IS_ABSOLUTE "\$\{COMGR_BC2H_EXECUTABLE\}"/,
      /add_executable\(bc2h IMPORTED GLOBAL\)/, /add_executable\(bc2h \$\{CMAKE_CURRENT_BINARY_DIR\}\/bc2h\.c\)/,
      /COMGR_NATIVE_CLANG_RESOURCE_DIR}\/include\/opencl-c-base\.h/, /set\(clang_pch_compiler "\$\{COMGR_NATIVE_CLANG_EXECUTABLE\}"\)/,
      /set\(clang_pch_compiler "\$<TARGET_FILE:clang>"\)/, /-cc1 \$\{clang_pch_resource_dir\} -x cl-header -triple amdgcn-amd-amdhsa/,
    ]);
    assert.doesNotMatch(patch, /CROSSCOMPILING_EMULATOR|fake|emulat/i);

    for (const tool of [ "cmake", "ninja" ]) {
      const probe = spawnSync(tool, [ "--version" ], { encoding: "utf8" });
      if (probe.error || probe.status !== 0) { t.skip("CMake and Ninja are required for PCH branch checks"); return; }
    }
    const f = pchPatchFixture(t, patch);
    for (const cross of [ false, true ]) {
      const build = path.join(f.root, cross ? "cross-build" : "native-build"), result = configurePchFixture(f, build, cross);
      assert.equal(result.status, 0, result.stdout + result.stderr);
      assert.match(result.stdout, cross ? /PCH_FIXTURE_CROSSCOMPILING=TRUE/ : /PCH_FIXTURE_CROSSCOMPILING=FALSE/);
      const ninja = fs.readFileSync(path.join(build, "build.ninja"), "utf8");
      assert.equal(ninja.includes(f.nativeClang.replaceAll(" ", "$ ")), cross);
      assert.equal(ninja.includes(f.targetClang.replaceAll(" ", "$ ")), !cross);
      if (!cross) { assert.doesNotMatch(ninja, /-resource-dir/); continue; }
      assert.match(ninja, /-cc1 -resource-dir .*lib\/clang\/21 -x cl-header -triple amdgcn-amd-amdhsa/);
      assert.match(ninja, /-Werror -O3 -Dcl_khr_fp64 -Dcl_khr_fp16 -DNDEBUG -cl-std=CL1\.2/);
    }

    const foreignHeader = writeFile(path.join(f.root, "Intel 2026.2/include/opencl-c.h"), "unselected OpenCL header\n");
    for (const [ tag, override, pattern ] of [
      [ "relative", { nativeClang: "relative/clang" }, /explicit native LLVM 21 Clang resources/ ],
      [ "missing", { nativeClang: path.join(f.root, "absent-clang") }, /explicit native LLVM 21 Clang resources/ ],
      [ "rel-res", { resourceDir: "relative/resource" }, /explicit native LLVM 21 Clang resources/ ],
      [ "wrong-hdr", { header: foreignHeader }, /must use the native LLVM 21 OpenCL-C header/ ],
    ]) {
      const res = configurePchFixture({ ...f, ...override }, path.join(f.root, `${tag}-build`), true);
      assert.notEqual(res.status, 0);
      assert.match((res.stdout || "") + (res.stderr || ""), pattern);
    }
  });

  test("audits Intel 2026.2 compiler identities, bc2h ELF, CMake cache, 18 COFF host TUs, 71 bitcodes, and File API", t => {
    const f = fixture_1(t), plan = windowsComgrSdkPlan(f.input);
    const idBuild = f.at("id-build"), { CXX } = writeCompilerIds(idBuild, "3.31.8", "2026.2.0");
    assert.deepEqual(Object.keys(verifyIntelCompilerIdentity_1(idBuild)), [ "c", "cxx" ]);
    writeFile(CXX, 'set(CMAKE_CXX_COMPILER_ID "Clang")\nset(CMAKE_CXX_COMPILER_VERSION "21.1.8")\n');
    assert.throws(() => verifyIntelCompilerIdentity_1(idBuild), /IntelLLVM 2026\.2/);

    const bcBuild = f.at("bc2h-build"), bcCompiler = f.at("intel/bin/icx");
    writeFile(path.join(bcBuild, "CMakeFiles/3.31.8/CMakeCCompiler.cmake"),
      `set(CMAKE_C_COMPILER_ID "IntelLLVM")\nset(CMAKE_C_COMPILER_VERSION "2026.2.0")\nset(CMAKE_C_COMPILER "${bcCompiler}")\n`);
    assert.equal(verifyNativeIntelCompilerIdentity(bcBuild, bcCompiler).version, "2026.2.0");
    const bcSrc = writeFile(path.join(bcBuild, "bc2h.c"), "int main(void) { return 0; }\n");
    const bcObj = writeFile(path.join(bcBuild, "CMakeFiles/bc2h.dir/bc2h.c.o"), elfExecutable(32));
    const auditBc = flags => {
      const command = `"${bcCompiler}" ${flags} -c "${bcSrc}" -o "${bcObj}"`;
      const cmds = writeJson(path.join(bcBuild, "compile_commands.json"), [
        { file: bcSrc, directory: bcBuild, output: bcObj, command },
      ]);
      return auditBc2hCompileCommands(cmds, bcCompiler, bcBuild, bcSrc, bcObj);
    };
    assert.equal(auditBc("-O2").sha256Object, fileHash(bcObj));
    assert.throws(() => auditBc("--target=x86_64-pc-windows-msvc"), /Intel Linux/);

    const text = cacheText({
      ...plan.definitions, ...plan.compilerTools, CMAKE_SYSTEM_NAME: "Windows",
      CMAKE_C_FLAGS_RELEASE: "/O2 /DNDEBUG", CMAKE_CXX_FLAGS_RELEASE: "/O2 /DNDEBUG",
      CMAKE_TRY_COMPILE_TARGET_TYPE: "STATIC_LIBRARY",
    });
    const cache = writeFile(f.at("CMakeCache.txt"), text);
    assert.equal(verifyComgrCache(cache, plan), cache);
    writeFile(cache, text.replace("COMGR_EMBEDDED_RESOURCES:STRING=ON", "COMGR_EMBEDDED_RESOURCES:STRING=OFF"));
    assert.throws(() => verifyComgrCache(cache, plan), /COMGR_EMBEDDED_RESOURCES/);

    const cSrc = f.at("comgr-src"), cBuild = f.at("comgr-build"), cCompiler = f.at("Intel 2026.2/bin/icx-cl");
    const entries = hostSources.map(name => {
      const file = writeFile(path.join(cSrc, name), "void fixture() {}\n");
      const output = path.join(cBuild, "CMakeFiles/amd_comgr.dir", name + ".obj");
      return { file, directory: cBuild, output, command: `"${cCompiler}" --target=x86_64-pc-windows-msvc /MT /EHsc /GR /c "${file}" /Fo"${output}"` };
    });
    const cCmds = writeJson(path.join(cBuild, "compile_commands.json"), entries);
    assert.equal(auditComgrCompileCommands(cCmds, cCompiler, cSrc, cBuild, false).count, 18);
    for (const entry of entries) { writeFile(entry.output, Buffer.from([ 0x64, 0x86, ...Array(30).fill(0) ])); }
    const auditBuilt = () => auditComgrCompileCommands(cCmds, cCompiler, cSrc, cBuild, true);
    const audited = auditBuilt();
    assert.equal(audited.objects.length, 18);
    const members = audited.objects.map(r => path.relative(cBuild, r.output).split(path.sep).join("/"));
    assert.deepEqual(auditComgrArchiveMembers(members.join("\n"), audited.objects, cBuild).sort(), members.sort());
    assert.throws(() => auditComgrArchiveMembers("../amd_comgr.obj", audited.objects, cBuild), /exactly its 18 original COFF/);

    const baseCmd = entries[0].command;
    const writeCommand = command => writeJson(cCmds, [{ ...entries[0], command }, ...entries.slice(1) ]);
    writeCommand(baseCmd + " /MT");
    assert.equal(auditBuilt().count, 18);
    for (const command of [ baseCmd.replace("/MT", "/MD"), baseCmd.replace("/MT", "-MD"), baseCmd + " -isystem /usr/include" ]) {
      writeCommand(command);
      assert.throws(auditBuilt, /wrong compiler, ABI/);
    }
    writeJson(cCmds, entries);
    writeFile(entries[0].output, Buffer.from([ 0x4c, 0x01, ...Array(30).fill(0) ]));
    assert.throws(auditBuilt, /x64 COFF/);

    const { install: devInstall, bitcodeDir: devBitcodeDir, configFile: devConfig, receiptFile: devReceipt } =
      writeWindowsDeviceResourcesFixture(f.at("device"), { revision });
    const bitcodeDir = devBitcodeDir || path.join(devInstall, "amdgcn/bitcode");
    const proof = verifyWindowsDeviceResources(devReceipt, devInstall);
    assert.equal(proof.files.length, 72);
    assert.equal(proof.device[devConfig], fileHash(devConfig));
    const untracked = writeFile(path.join(bitcodeDir, "untracked.bc"), "extra\n");
    assert.throws(() => verifyWindowsDeviceResources(devReceipt, devInstall), /71-file set/);
    fs.unlinkSync(untracked);
    writeFile(path.join(bitcodeDir, "ocml.bc"), "changed\n");
    assert.throws(() => verifyWindowsDeviceResources(devReceipt, devInstall), /bytes differ/);

    const apiSrc = mkdir(f.at("api-src")), apiBuild = f.at("api-build");
    writeCodeModel(apiSrc, apiBuild, [{ id: "unexpected-id", jsonFile: "target.json" }]);
    const target = (type, file) => writeJson(path.join(apiBuild, ".cmake/api/v1/reply/target.json"),
      { name: "amd_comgr", type, artifacts: [{ path: file }]});
    target("STATIC_LIBRARY", "lib/amd_comgr_7.lib");
    assert.equal(comgrArchive(apiBuild, apiSrc).archive, path.join(apiBuild, "lib/amd_comgr_7.lib"));
    target("EXECUTABLE", "bin/amd_comgr.exe");
    assert.throws(() => comgrArchive(apiBuild, apiSrc), /original static COFF/);
  });
});

const directory = path.join(__dirname, "native/dpcpp-static");
const cmake = fs.readFileSync(path.join(directory, "CMakeLists.txt"), "utf8");
const readPatch = name => fs.readFileSync(path.join(repo, "runtime", name + ".patch"), "utf8");
const commonPatch = readPatch("dpcpp-static-adapters"), patch = readPatch("dpcpp-static-windows");
const levelZeroPatch = readPatch("level-zero-static-complete"), levelZeroWindowsPatch = readPatch("level-zero-static-windows");
const pinnedSource = process.env["MOM_PINNED_WINDOWS_SOURCE"];
const registryName = "unified-runtime/source/loader/ur_adapter_registry.hpp";
const loaderName = "unified-runtime/source/loader/ur_loader.cpp";
const pinnedFiles = [
  "unified-runtime/cmake/helpers.cmake", "sycl/source/detail/global_handler.cpp", "sycl/source/detail/windows_ur.cpp",
  "unified-runtime/source/adapters/CMakeLists.txt", "unified-runtime/source/adapters/cuda/CMakeLists.txt",
  "unified-runtime/source/adapters/level_zero/CMakeLists.txt", "unified-runtime/source/loader/CMakeLists.txt",
  registryName, loaderName,
];

const addedLines = text => text.split("\n").filter(l => /^\+(?!\+)/.test(l)).map(l => l.slice(1)).join("\n");

function patchBlock(source, name) {
  const marker = `diff --git a/${name} b/${name}\n`, start = source.indexOf(marker);
  assert.ok(start >= 0, `Missing patch block: ${name}`);
  const end = source.indexOf("\ndiff --git ", start + marker.length);
  return source.slice(start, end < 0 ? source.length : end);
}

// Keep the compile-time failure control separate from probes that deliberately exit nonzero.
function probe(file, name, flags = [ "-std=c++17" ], passes = true) {
  const exe = path.join(path.dirname(file), name);
  const built = spawnSync("c++", [ ...flags, ...cppWarnings, file, "-o", exe ], { encoding: "utf8", timeout: 30000 });
  if (!passes) {
    assert.notEqual(built.status, 0);
    assert.match(built.stderr, /redefinition/);
    return;
  }
  assert.equal(built.status, 0, built.stderr);
  return (args = [], status = 0) => expectRun(exe, args, { timeout: 5000, status }).stdout;
}

const levelZeroFlags = native => native ? [ "-std=c++14", "-DMOM_EMBEDDED_LEVEL_ZERO=1" ] : [ "-std=c++14" ];

function applyPinnedSource(t) {
  if (!pinnedSource) { t.skip("Set MOM_PINNED_WINDOWS_SOURCE explicitly for pinned-source applicability"); return null; }
  const root = tempDir(t, "mom-win-static-sycl-");
  for (const name of pinnedFiles) {
    const source = path.join(pinnedSource, name), destination = path.join(root, name);
    assert.ok(fs.existsSync(source), `Missing pinned source file: ${source}`);
    fs.mkdirSync(path.dirname(destination), { recursive: true });
    fs.copyFileSync(source, destination);
  }
  const registryPath = path.join(root, registryName), loaderPath = path.join(root, loaderName);
  assert.doesNotMatch(fs.readFileSync(registryPath, "utf8"), /MOM_NATIVE_STATIC_ADAPTERS|isAdapterEnabled/);
  assert.doesNotMatch(fs.readFileSync(loaderPath, "utf8"), /MOM_NATIVE_STATIC_ADAPTERS|mom_ur_level_zero_v2_factory/);

  for (const input of [ commonPatch, patch ]) {
    for (const args of [[ "apply", "--check" ], [ "apply" ]]) {
      expectRun("git", args, { cwd: root, input, timeout: 30000 });
    }
    if (input === commonPatch) {
      assert.match(fs.readFileSync(loaderPath, "utf8"), /UR_STATIC_ADAPTER_LEVEL_ZERO_V2[\s\S]*mom_ur_level_zero_v2_factory/);
    }
  }
  return { root, registryPath, loaderPath };
}

test.describe("Windows static SYCL compiler tool selection", { skip: process.platform !== "linux" }, () => {
  test("omits CMAKE_MT for Intel direct-LLD builds while keeping it in the default Clang plan", () => {
    const desc = windowsControllerConfig("/tools");
    const intel = windowsStaticSdkPlan({}, desc, "/dpcpp", "/cuda", "/output", 2, true);
    assert.equal(Object.hasOwn(intel.compilerTools, "CMAKE_MT"), false);
    assert.doesNotMatch(intel.toolchain, /llvm-mt|CMAKE_MT/);
    assert.equal(intel.compilerTools.CMAKE_LINKER, "/tools/lld-link");
    assert.match(intel.ruleOverrideText, /<CMAKE_LINKER> \/NOLOGO/);

    const clang = windowsStaticSdkPlan({}, desc, "/dpcpp", "/cuda", "/output", 2);
    assert.equal(clang.compilerTools.CMAKE_MT, "/tools/llvm-mt");
    assert.match(clang.toolchain, /set\(CMAKE_MT /);
  });

  test("cached options cannot enable a source compiler or mock adapter in the static runtime", t => {
    const options = extractBetween(cmake, "set(SYCL_SOURCE_DIR ", "add_custom_target(sycl-headers)");
    const root = tempDir(t, "mom-win-static-options-"), script = writeFile(path.join(root, "options.cmake"), [
      options,
      "if(SYCL_ENABLE_EXTENSION_JIT OR NOT UR_STATIC_LOADER OR UR_BUILD_ADAPTER_MOCK)",
      '  message(FATAL_ERROR "Static runtime options changed")', "endif()",
    ].join("\n"));
    expectRun("cmake", [ "-DWIN32=ON", "-DSYCL_ENABLE_EXTENSION_JIT=ON", "-DUR_STATIC_LOADER=OFF",
      "-DUR_BUILD_ADAPTER_MOCK=ON", "-P", script ], { timeout: 5000 });
  });
});

test.describe("Static Windows SYCL linkage boundaries", { skip: process.platform !== "linux" }, () => {
  test("scopes CRT lowering, Level Zero V2 static policy, Windows CMake flags, and static export headers", t => {
    const options = cmake.indexOf("target_compile_options(sycl_object PRIVATE -fno-builtin)");
    const winStart = cmake.lastIndexOf("if(WIN32)", options);
    assert.ok(options >= 0 && winStart >= 0 && cmake.indexOf("endif()", winStart) > options);
    assert.equal((cmake.match(/target_compile_options\(sycl_object PRIVATE -fno-builtin\)/g) || []).length, 1);

    const shutdownBody = addedLines(patch).match(/extern "C" void mom_native_sycl_prepare_shutdown\(\) \{([\s\S]*?)\}/)?.[1];
    assert.equal(shutdownBody?.trim(), "GlobalHandler::registerStaticVarShutdownHandler();");

    const root = tempDir(t, "mom-win-static-sycl-"), helpersBlock = patchBlock(patch, "unified-runtime/cmake/helpers.cmake");
    for (const after of [ false, true ]) {
      const lines = helpersBlock.split("\n")
        .filter(l => l.startsWith(" ") || (l.startsWith(after ? "+" : "-") && !l.startsWith(after ? "+++" : "---")))
        .map(l => l.slice(1));
      const assertions = [
        "set(UR_STATIC_ADAPTER_L0 ON)", "set(UR_STATIC_ADAPTER_CUDA ON)",
        ...[ "LEVEL_ZERO", "LEVEL_ZERO_V2", "CUDA" ].flatMap(name => [
          `ur_adapter_is_static(${name} actual)`, `if(NOT actual STREQUAL "${!after && name === "LEVEL_ZERO_V2" ? "FALSE" : "TRUE"}")`,
          `message(FATAL_ERROR "Incorrect static policy for ${name}")`, "endif()",
        ]),
        "set(UR_STATIC_ADAPTER_L0 OFF)", "ur_adapter_is_static(LEVEL_ZERO_V2 actual)", "if(actual)", 'message(FATAL_ERROR "Dynamic V2 became static")', "endif()",
      ];
      const file = writeFile(path.join(root, after ? "after.cmake" : "before.cmake"), [ ...lines, ...assertions ].join("\n"));
      expectRun("cmake", [ "-P", file ], { timeout: 5000 });
    }

    const source = path.join(root, "source");
    const runtimeIdx = cmake.indexOf("add_library(mom-sycl-static STATIC $<TARGET_OBJECTS:sycl_object>)");
    assert.ok(runtimeIdx >= 0);
    const policySource = extractBetween(cmake.slice(runtimeIdx), "if(WIN32)", "\nendif()", { inclusiveEnd: true });
    writeFile(path.join(source, "policy.cmake"), policySource);
    writeFile(path.join(source, "empty.cpp"), "int value;\n");
    writeFile(path.join(source, "CMakeLists.txt"),
      "cmake_minimum_required(VERSION 3.20)\nproject(policy LANGUAGES CXX)\n" +
      "add_library(sycl_object OBJECT empty.cpp)\ntarget_compile_options(sycl_object PRIVATE /MD -O2)\n" +
      "add_library(ur_loader INTERFACE)\nadd_library(ur_common INTERFACE)\ninclude(policy.cmake)\n" +
      "get_target_property(options sycl_object COMPILE_OPTIONS)\nget_target_property(crt sycl_object MSVC_RUNTIME_LIBRARY)\n" +
      // eslint-disable-next-line no-template-curly-in-string -- Expanded by CMake, not JavaScript.
      'file(WRITE "${CMAKE_BINARY_DIR}/policy.txt" "${options}\\n${crt}\\n")\n');
    for (const windows of [ false, true ]) {
      const out = path.join(root, windows ? "windows" : "linux");
      expectRun("cmake", [ "-S", source, "-B", out, "-DWIN32=" + (windows ? "ON" : "OFF") ], { timeout: 30000 });
      const policy = fs.readFileSync(path.join(out, "policy.txt"), "utf8");
      assert.match(policy, /-O2/);
      if (windows) {
        assert.doesNotMatch(policy, /\/MD/);
        assertMatches(policy, [ /^MultiThreaded$/m, /\/FI.*static-windows\.h/, /-fno-builtin/ ]);
      } else {
        assert.match(policy, /\/MD/);
        assert.doesNotMatch(policy, /MultiThreaded|\/FI|-fno-builtin/);
      }
    }

    const exportsFile = writeFile(path.join(root, "exports.cpp"),
      `#include <type_traits>\n#include ${JSON.stringify(path.join(directory, "static-windows.h"))}\n` +
      '__SYCL_EXPORT int exported();\n__SYCL_EXPORT_DEPRECATED("old") int oldExport();\n__SYCL_DLL_LOCAL int local();\n' +
      "static_assert(std::is_same_v<decltype(exported), int()>);\n");
    expectRun("c++", [ "-std=c++17", ...cppWarnings, "-fsyntax-only", exportsFile ], { timeout: 30000 });
  });

  test("verifies embedded Level Zero app-layer rejection, context lifetime, and dynamic-only UR loader delegation", t => {
    const root = tempDir(t, "mom-win-static-sycl-"), lzAdded = addedLines(levelZeroPatch);
    const guard = lzAdded.match(/#if defined\(MOM_EMBEDDED_LEVEL_ZERO\)\n[\s\S]*?\n#else/)?.[0] || "#if 0\n#else";
    const layersFile = writeFile(path.join(root, "layers.cpp"), `#include <cstring>
enum Result { ZE_RESULT_SUCCESS, ZE_RESULT_ERROR_UNSUPPORTED_FEATURE, StaleLayer };
int selected = -1, loads = 0;
bool getenv_tobool(const char *name) {
  const char *names[] = {"ZE_ENABLE_VALIDATION_LAYER", "ZE_ENABLE_TRACING_LAYER", "ZET_ENABLE_API_TRACING_EXP"};
  return selected >= 0 && std::strcmp(name, names[selected]) == 0;
}
struct Logger { void log_error(const char *) {} } logger;
Logger *zel_logger = &logger;
Result initialize() {
${guard}
  ++loads; return StaleLayer;
#endif
  return ZE_RESULT_SUCCESS;
}
int main() {
#ifdef MOM_EMBEDDED_LEVEL_ZERO
  if (initialize() != ZE_RESULT_SUCCESS || loads) return 1;
  for (selected = 0; selected < 3; ++selected)
    if (initialize() != ZE_RESULT_ERROR_UNSUPPORTED_FEATURE || loads) return 2;
#else
  if (initialize() != StaleLayer || loads != 1) return 3;
#endif
  return 0;
}\n`);
    for (const native of [ false, true ]) { probe(layersFile, native ? "native" : "shared", levelZeroFlags(native))(); }

    const lifetimeBody = lzAdded.match(/#if defined\(MOM_EMBEDDED_LEVEL_ZERO\) && defined\(_WIN32\)\n([\s\S]*?)\n#endif/)?.[1] || "";
    const lifetimeFile = writeFile(path.join(root, "lifetime.cpp"), `#include <memory>\n#include <cstdlib>
int live = 0, destroyed = 0; bool initialized = false;
struct Context { Context() { ++live; } ~Context() { --live; ++destroyed; } };
namespace ze_lib { using context_t = Context; context_t *context = nullptr; }
namespace loader { using context_t = Context; context_t *context = nullptr; }
struct Observer { ~Observer() { if (initialized && (live || destroyed != 2 || ze_lib::context || loader::context)) std::abort(); } } observer;
namespace ze_lib { ${lifetimeBody} }
int main() { initialized = live == 2 && ze_lib::context && loader::context; return initialized ? 0 : 1; }\n`);
    probe(lifetimeFile, "lifetime", [ "-std=c++14" ])();

    const before = patch.match(/^-void \*getURLoaderLibrary\(\)[^\n]+/m)?.[0].slice(1), pLines = patch.split("\n");
    const lStart = pLines.findIndex(l => l === "+void *getURLoaderLibrary() {"), lEnd = pLines.findIndex((l, i) => i > lStart && l === "+}");
    assert.ok(before && lStart >= 0 && lEnd > lStart);
    const after = pLines.slice(lStart, lEnd + 1).map(l => l.slice(1)).join("\n");
    for (const [ name, body, staticMode, expected ] of [[ "before-static", before, true, 1 ], [ "after-static", after, true, 0 ], [ "after-dynamic", after, false, 0 ]]) {
      const lookupFile = writeFile(path.join(root, "lookup.cpp"), `${staticMode ? "#define SYCL_UR_STATIC_LOADER\n" : ""}static int calls=0,token;\n` +
        `void* getPreloadedURLib(){++calls;return &token;}\n${body}\nint main(){auto* r=getURLoaderLibrary();return ${staticMode ? "r!=nullptr || calls!=0" : "r!=&token || calls!=1"};}\n`);
      probe(lookupFile, "lookup-" + name)([], expected);
    }
  });

  test("applies common and Windows patches cleanly to pinned source and verifies context_t::init decisions", t => {
    const applied = applyPinnedSource(t);
    if (!applied) { return; }
    const { root, registryPath, loaderPath } = applied;
    const loaderBlock = patchBlock(patch, loaderName), registryBlock = patchBlock(patch, registryName);
    for (const macro of [ "LEVEL_ZERO", "LEVEL_ZERO_V2", "OPENCL", "CUDA" ]) { assert.match(loaderBlock, new RegExp(`UR_STATIC_ADAPTER_${macro}`)); }
    assert.doesNotMatch(registryBlock.slice(registryBlock.indexOf("+#if defined(MOM_NATIVE_STATIC_ADAPTERS)"), registryBlock.indexOf("+#else")),
      /UR_ADAPTERS_SEARCH_PATH|getEnvAdapterSearchPaths|discoverKnownAdapters/);
    for (const pattern of [ /MOM_NATIVE_STATIC_ADAPTERS/, /UR_ADAPTERS_FORCE_LOAD|adaptersForceLoaded/, /restoreErrorMode\(\);\n\+\s*return/, /#if !defined\(MOM_NATIVE_STATIC_ADAPTERS\)/ ]) {
      assert.match(loaderBlock, pattern);
    }
    const appliedLoader = fs.readFileSync(loaderPath, "utf8");
    assertMatches(appliedLoader, [ /LibLoader::loadAdapterLibrary/, /mom_ur_level_zero_v2_factory/ ]);
    assert.match(fs.readFileSync(registryPath, "utf8"), /MOM_NATIVE_STATIC_ADAPTERS/);
    expectRun("git", [ "apply", "--reverse", "--check" ], { cwd: root, input: patch, timeout: 30000 });

    const init = extractCppBlock(appliedLoader, "ur_result_t context_t::init() {");
    const body = init.slice(init.indexOf("{") + 1, init.lastIndexOf("}"));
    assert.match(body, /#if defined\(MOM_NATIVE_STATIC_ADAPTERS\)[\s\S]*staticAdapterRegistered/);
    assert.match(body, /#if !defined\(MOM_NATIVE_STATIC_ADAPTERS\)[\s\S]*LibLoader::loadAdapterLibrary/);

    const harness = bodyText => String.raw`#include <iostream>
#include <set>
#include <string>
#include <vector>
using ur_result_t = int; using UINT = unsigned int;
constexpr ur_result_t UR_RESULT_SUCCESS = 0, UR_RESULT_ERROR_UNSUPPORTED_FEATURE = 44, MOCK_FACTORY_FAILURE = 77;
constexpr UINT SEM_FAILCRITICALERRORS = 1;
static UINT error_mode = 0; static int set_error_mode_calls = 0, dynamic_calls = 0, factory_calls = 0, dynamic_handle = 0;
UINT SetErrorMode(UINT m) { ++set_error_mode_calls; UINT p = error_mode; error_mode = m; return p; }
#define MAKE_LIBRARY_NAME(name, version) name
struct Ddi {}; struct Platform { Ddi dditable{}; explicit Platform(void *) {} };
struct MockPath { std::string value; std::string string() const { return value; } };
struct AdapterRegistry {
  bool forceLoaded = false; std::set<std::string> enabled, staticallyLoaded; std::vector<std::vector<MockPath>> paths;
  bool adaptersForceLoaded() const { return forceLoaded; }
  bool isAdapterEnabled(const char *n) const { return enabled.count(n) != 0; }
  void markAdapterAsStaticallyLoaded(const char *n) { staticallyLoaded.insert(n); }
  bool isStaticallyLoaded(const MockPath &p) const { return staticallyLoaded.count(p.value) != 0; }
  auto begin() const { return paths.begin(); } auto end() const { return paths.end(); }
};
static ur_result_t level_zero_result = 0, level_zero_v2_result = 0, opencl_result = 0, cuda_result = 0;
namespace ur { namespace level_zero { ur_result_t urAdapterGetDdiTables(Ddi *) { ++factory_calls; return level_zero_result; } }
namespace opencl { ur_result_t urAdapterGetDdiTables(Ddi *) { ++factory_calls; return opencl_result; } } }
extern "C" ur_result_t mom_ur_level_zero_v2_factory(Ddi *) { ++factory_calls; return level_zero_v2_result; }
extern "C" ur_result_t mom_ur_cuda_factory(Ddi *) { ++factory_calls; return cuda_result; }
struct LibLoader { static void *loadAdapterLibrary(const char *) { ++dynamic_calls; return &dynamic_handle; } };
bool getenv_tobool(const char *, bool fb = false) { return fb; }
struct context_t { AdapterRegistry adapter_registry; std::vector<Platform> platforms; bool forceIntercept = false, intercept_enabled = false;
  ur_result_t init() { ${bodyText} }
};
int main(int argc, char **argv) {
  context_t c; const std::string s = argc > 1 ? argv[1] : "all";
  const auto add = [&](const char *n) { c.adapter_registry.enabled.insert(n); c.adapter_registry.paths.push_back({MockPath{n}}); };
  if (s == "all" || s == "search" || s == "fail-v2" || s == "fail-cuda" || s == "force") {
    for (auto *n : {"ur_adapter_level_zero", "ur_adapter_level_zero_v2", "ur_adapter_opencl", "ur_adapter_cuda"}) add(n);
  } else if (s == "only-v2") add("ur_adapter_level_zero_v2");
  else if (s == "only-cuda") add("ur_adapter_cuda");
  if (s == "search" || s == "dynamic") { c.adapter_registry.paths = {{MockPath{"malicious.dll"}}}; }
  c.adapter_registry.forceLoaded = s == "force";
  if (s == "fail-v2") level_zero_v2_result = MOCK_FACTORY_FAILURE;
  if (s == "fail-cuda") cuda_result = MOCK_FACTORY_FAILURE;
  ur_result_t r = c.init(); if (error_mode != 0) return 2;
  std::cout << r << ' ' << dynamic_calls << ' ' << factory_calls << ' ' << set_error_mode_calls << '\n';
  return 0;
}`;
    const staticMacros = [ "UR_STATIC_ADAPTER_LEVEL_ZERO", "UR_STATIC_ADAPTER_LEVEL_ZERO_V2", "UR_STATIC_ADAPTER_OPENCL", "UR_STATIC_ADAPTER_CUDA" ];
    const buildLoader = (tag, bodyText, defines) => {
      const file = writeFile(path.join(root, `loader-${tag}.cpp`), harness(bodyText));
      const flags = [ "-std=c++17", "-D_WIN32", ...(bodyText === body ? [] : [ "-Wno-unused-but-set-variable" ]) ];
      const run = probe(file, "loader-" + tag, [ ...flags, ...defines.map(d => "-D" + d) ]);
      return scenario => run([ scenario ]).trim().split(/\s+/).map(Number);
    };
    const runNative = buildLoader("native", body, [ "MOM_NATIVE_STATIC_ADAPTERS", ...staticMacros ]);
    for (const [ scenario, expected ] of [
      [ "all", [ 0, 0, 4, 2 ]], [ "only-v2", [ 0, 0, 1, 2 ]], [ "only-cuda", [ 0, 0, 1, 2 ]], [ "search", [ 0, 0, 4, 2 ]],
      [ "force", [ 44, 0, 0, 2 ]], [ "empty", [ 44, 0, 0, 2 ]], [ "fail-v2", [ 77, 0, 2, 2 ]], [ "fail-cuda", [ 77, 0, 4, 2 ]],
    ]) { assert.deepEqual(runNative(scenario), expected, scenario); }
    assert.deepEqual(buildLoader("static", body, staticMacros)("all"), [ 0, 0, 4, 2 ]);
    assert.deepEqual(buildLoader("dynamic", body, [])("dynamic"), [ 0, 1, 0, 2 ]);

    const nativeClosure = /\n#if defined\(MOM_NATIVE_STATIC_ADAPTERS\)\n {2}\/\/ Native owns the linked factories[\s\S]*?\n#endif\n/;
    assert.match(body, nativeClosure);
    const brokenRun = buildLoader("broken", body.replace(nativeClosure, "\n"), [ "MOM_NATIVE_STATIC_ADAPTERS", ...staticMacros ]);
    assert.notDeepEqual(brokenRun("empty"), [ 44, 0, 0, 2 ]);
  });
});

test.describe("Embedded Windows loader artifact ownership", { skip: process.platform !== "linux" }, () => {
  directoryTest("guards embedded DllMain ownership and excludes DLL resources only in native mode", "mom-win-static-sycl-", (root) => {
    const guard = levelZeroWindowsPatch.match(/^\+(#if !defined\(L0_STATIC_LOADER_BUILD\)[^\n]+)$/m)?.[1];
    assert.ok(guard);
    for (const [ name, condition, native, passes ] of [[ "before", "#ifndef L0_STATIC_LOADER_BUILD", true, false ], [ "native", guard, true, true ], [ "shared", guard, false, true ]]) {
      const file = writeFile(path.join(root, "entry.cpp"),
        `#ifdef MOM_EMBEDDED_LEVEL_ZERO\nextern "C" int DllMain() {return 1;}\n#endif\n${condition}\nextern "C" int DllMain() {return 2;}\n#endif\n` +
        "int main() {\n#ifdef MOM_EMBEDDED_LEVEL_ZERO\nreturn DllMain() != 1;\n#else\nreturn DllMain() != 2;\n#endif\n}\n");
      const run = probe(file, name, levelZeroFlags(native), passes);
      if (passes) { run(); }
    }

    const body = addedLines(patchBlock(levelZeroWindowsPatch, "source/CMakeLists.txt"));
    assert.match(body, /target_sources/);
    const cmakeFile = writeFile(path.join(root, "resource.cmake"),
      "function(target_sources)\nset(resource_seen TRUE PARENT_SCOPE)\nendfunction()\nset(TARGET_LOADER_NAME ze_loader)\n" + body +
      '\nif(MOM_EMBEDDED_LEVEL_ZERO AND resource_seen)\nmessage(FATAL_ERROR "Native archive kept a DLL resource")\nendif()\n' +
      'if(NOT MOM_EMBEDDED_LEVEL_ZERO AND NOT resource_seen)\nmessage(FATAL_ERROR "Non-native resource behavior changed")\nendif()\n');
    for (const native of [ "ON", "OFF" ]) {
      expectRun("cmake", [ "-DMOM_EMBEDDED_LEVEL_ZERO=" + native, "-P", cmakeFile ], { timeout: 5000 });
    }
  });
});

const source = readScript("build-windows-multicompiler.ps1");
const oneapi = readScript("build-windows.ps1");
const loadCache = `. ${psQuote(scriptPath("windows-msbuild-cache.ps1"))}`;

test.describe("Windows incremental build orchestration", { concurrency: false }, () => {

  test("scoped Windows producers keep the default full build and isolate CPU/portable outputs", () => {
    assertMatches(source, [
      /\[ValidateSet\('all','cpu','portable'\)\]\[string\]\$Scope = 'all'/,
      /if \(\$Scope -eq 'all' -and \$Backend -in @\('all','nvidia'\)[\s\S]*?Assert-MomCudaCompilerSdk/,
      /if \(\$Scope -ne 'cpu' -and \$Backend -eq 'all'[\s\S]*?Test-MomDpcppToolchain/,
      /if \(\$Scope -ne 'portable'\) \{\s+& "\$PSScriptRoot\\build-windows\.ps1"/,
      /if \(\$Scope -eq 'all' -and \$Backend -in @\('all','intel'\)\)/,
      /if \(\$Scope -eq 'portable' -or \(\$Scope -eq 'all'[\s\S]*?-PortableOpencl/,
      /Save-Compiler dpcpp-opencl -SyclDll '[^']+' -RuntimeOnly/,
      /Save-DpcppRuntime -Name dpcpp-opencl/,
      /portable-only scope must not publish a mom\.node/,
      /CPU-only scope did not produce build\\Release\\mom\.node/,
    ]);
  });

  test("every Windows build entrypoint normalizes before compiler environment setup", () => {
    assertBefore(source, "Initialize-MomBuildEnvironment $repo", "$supportedCompilers =");
    assertBefore(oneapi, "Initialize-MomBuildEnvironment $repoRoot", "Invoke-MominerNative { node -v }");
    assertRows(buildWorkers, (name) =>
      assertBefore(readScript(name), "Initialize-MomBuildEnvironment $RepoRoot", "scripts\\import-vcvars.ps1"));
    const helper = fs.readFileSync(buildHelper, "utf8");
    assertMatches(helper, [ /build-environment\.js'\) --json/, /\$normalizeExit = \$global:LASTEXITCODE/ ]);
    assertBefore(helper, "if (-not $env:npm_package_json)", "$global:LASTEXITCODE = $null");
    assertBefore(helper, "if ($normalizeExit -eq 3)", "$env:PATH = $normalizedPath");
  });

  windowsTest("Windows environment boundary consumes only successful npm scaffolds and rejects missing native status",
    fixture => {
      const initFn = extractBlock(buildHelper,
        "function Initialize-MomBuildEnvironment", "\nfunction Remove-MomAbandonedBuildReceipts");
      runBuild(fixture, String.raw`
$repo = ${psQuote(repo)}
$before = 'before;; intentional bin '
$canonical = 'canonical;' + [char]0x03b2 + '; ;'
function node([string]$Script, [string]$Option) {
  if (-not $Script.EndsWith('build-environment.js') -or $Option -ne '--json') { throw 'Wrong normalization CLI' }
  if ($null -ne $script:fixtureExit) { $global:LASTEXITCODE = $script:fixtureExit }
  return $script:fixtureOutput
}
function Assert-Caller([string]$Message) {
  Assert-Fixture ($env:PATH -eq $before -and $env:npm_package_json -eq 'fixture-anchor') $Message
}
foreach ($shadow in @(0, $null)) {
  $local:LASTEXITCODE = $shadow
  $env:PATH = $before; $env:npm_package_json = 'fixture-anchor'
  $script:fixtureExit = 0; $script:fixtureOutput = '"canonical;\u03b2; ;"'
  Initialize-MomBuildEnvironment $repo
  Assert-Fixture ($env:PATH -eq $canonical -and -not $env:npm_package_json) 'Successful scaffold not consumed exactly'
  $script:fixtureExit = 17
  Initialize-MomBuildEnvironment $repo
  Assert-Fixture ($env:PATH -eq $canonical) 'Repeated boundary changed normalized PATH'
  $env:PATH = $before; $env:npm_package_json = 'fixture-anchor'
  $script:fixtureExit = 3; $script:fixtureOutput = $null
  Initialize-MomBuildEnvironment $repo
  Assert-Caller 'No-op changed caller environment'
  foreach ($exit in @(17, $null, 0)) {
    $script:fixtureExit = $exit
    $script:fixtureOutput = if ($exit -eq 0 -and $null -ne $exit) { '{}' } else { '"changed"' }
    Assert-Rejected { Initialize-MomBuildEnvironment $repo } 'Failed normalization was admitted'
    Assert-Caller 'Failed normalization changed environment'
  }
  $script:fixtureExit = 0; $script:fixtureOutput = '""'
  Initialize-MomBuildEnvironment $repo
  if ($env:PATH -and $env:PATH -ne '') { throw 'Empty caller PATH rejected' }
}
`, "BUILD_ENVIRONMENT_FIXTURE_OK", { setup: initFn });
    });

  test("Windows caches preserve stable node-gyp paths and isolate worker DLL publication", () => {
    assertBefore(source, "Assert-MomBuildArtifactPath (Join-Path $platformRoot '.mom-stage.obj') $platformRoot",
      "Move-Item $platformRoot $platformsHold");
    assertBefore(source, "Assert-MomBuildOutputTree $windowsBuild $platformRoot", "Remove-Item $windowsBuild");
    assert.match(source, /Move-Item -LiteralPath \$savedWindowsBuild \$platformRoot/);
    assert.match(source, /try \{\s+\$savedWindowsBuild = Join-Path \$platformsHold 'win'/);
    assert.match(source, /\$Compiler -eq 'all' -and \$Backend -eq 'all'/);
    for (const variant of [ "sycl-dpcpp-portable", "sycl-dpcpp-cuda", "sycl-dpcpp-spir64",
      "sycl-acpp-cuda", "sycl-acpp-hip" ]) {
      assert(source.includes(`-OutDir 'build\\.incremental\\${variant}'`));
      assert(source.includes(`-SyclDll 'build\\.incremental\\${variant}\\sycl.dll'`));
    }
    assert.match(oneapi, /TrackFileAccess=true/);
    assert.doesNotMatch(oneapi, /TrackFileAccess=false/);
    assert(oneapi.includes("'UseMultiToolTask=false'"));
    assert(oneapi.includes("/p:UseMultiToolTask=false /p:TrackFileAccess=true"));
    assert.doesNotMatch(oneapi, /UseMultiToolTask=true/);
    assert.match(oneapi, /if \(\$configureNeeded\) \{\s+Clear-MomMsbuildRelease[^\n]+\n\s+Remove-Item[^\n]+\n\s+Invoke-MominerNative/);
    assertMatches(oneapi, [ /MOM_FORCE_REBUILD -eq '1'/, /if \(\$configureNeeded\) \{\s+Clear-MomMsbuildRelease/ ]);
    assertBefore(oneapi, "node $nodeGyp install --ensure", "$toolchainRoots =");
    assertBefore(oneapi, "$toolchainRoots =", "$context = Initialize-MomIncrementalBuild");
    assertMatches(oneapi, [ /configure --msvs_version=2022 @configureHeaderArgs/, /\$incrementalCachePath \+ '\\'/ ]);
    assertIncludes(oneapi, [
      "Node = $nodeIdentity", "Inventory = $sourceInventory", "Binding = Get-MomBuildHash",
      "Script = Get-MomBuildHash", "$env:npm_config_nodedir", "$env:GYP_DEFINES",
    ]);
  });

  windowsTest("Windows configure gate skips edits but invalidates membership and force changes", fixture => {
    const buildWin = scriptPath("build-windows.ps1");
    const block = extractBlock(buildWin, "# Keep node-gyp's generated projects", "# Capture output");
    const configure = (failure, message) => `${block}\nif (${failure}) { throw ${psQuote(message)} }`;
    const saveState = "Write-MomBuildState $configureState @{ Key = $configureKey; Graph = $generatedGraphKey }";
    const headerFunction = extractBlock(buildWin, "function Get-MomNodeHeaderInputs", "\nfunction Find-MominerNodeGyp");
    writeFiles(fixture, { "native/input.cpp": "original", "binding.gyp": "{}", "build/mom.vcxproj": "fixture" });
    runBuild(fixture, [
      headerFunction,
      "Set-Location $fixture",
      "$repoRoot = $fixture",
      "$compilerDir = ''; $nodeGyp = ''; $msbuild = ''; $configureCalls = 0; $ensureCalls = 0",
      "$env:LOCALAPPDATA = Join-Path $repoRoot 'localappdata'; $env:npm_config_nodedir = ''; $env:npm_config_devdir = ''; $env:npm_config_target = ''",
      "function icx {}",
      "function Initialize-MomIncrementalBuild { param([string]$CacheDir); if (-not (Test-Path $nodeHeaders)) { throw 'Header fingerprint ran before admission' }; New-Item -ItemType Directory -Force $CacheDir | Out-Null; return 'fixture-tool-context' }",
      "function Invoke-MominerNative {",
      "  param([scriptblock]$Command, [string]$Name)",
      "  if ($Name -eq 'node-gyp configure') { $script:configureCalls++; return }",
      "  if ($Name -ne 'node-gyp install headers') { throw 'Unexpected fixture native call' }",
      "  $script:ensureCalls++; New-Item -ItemType Directory -Force $nodeHeaders | Out-Null",
      "  $marker = Join-Path $nodeHeaders 'installVersion'; if (-not (Test-Path $marker)) { Set-Content $marker '11' }",
      "  $libDir = Join-Path $nodeHeaders 'x64'; New-Item -ItemType Directory -Force $libDir | Out-Null",
      "  $lib = Join-Path $libDir 'node.lib'; if (-not (Test-Path $lib)) { Set-Content $lib 'node-import-library' }",
      "}",
      "$env:MOM_FORCE_REBUILD = ''",
      configure("$configureCalls -ne 1", "Missing initial configure"),
      saveState,
      "$input = Join-Path $repoRoot 'native\\input.cpp'; $object = Join-Path $repoRoot 'build/Release/input.obj'",
      "New-Item -ItemType Directory -Force (Split-Path -Parent $object) | Out-Null; Set-Content $object 'fixture-object'",
      "Write-MomBuildState $trackedStatePath @{ Sources=$sourceHashes; Outputs=@(@{Path=$object;Hash=Get-MomBuildHash $object;Inputs=$sourceHashes}) }",
      "$nodeLib = Join-Path $nodeHeaders 'x64\\node.lib'; $marker = Join-Path $nodeHeaders 'installVersion'",
      "if ($nodeLib -notin @($nodeHeaderInputs.Path)) { throw 'Selected Node import library was not fingerprinted' }",
      "(Get-Item $nodeLib).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(5); (Get-Item $marker).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(5)",
      configure("$configureCalls -ne 1", "Identical downloaded Node SDK bytes with fresh mtimes invalidated cache"),
      "Set-Content native\\input.cpp 'edited'",
      configure("$configureCalls -ne 1 -or $msbuildTarget -ne '/t:Build'", "Ordinary edit reconfigured"),
      saveState,
      "Set-Content native\\added.inc 'added'",
      configure("$configureCalls -ne 2 -or $msbuildTarget -ne '/t:Rebuild'", "Inventory change reused configure"),
      saveState,
      "$env:MOM_FORCE_REBUILD = '1'",
      configure("$configureCalls -ne 3", "Force control ignored"),
      "$env:MOM_FORCE_REBUILD = ''",
      "Set-Content build\\mom.vcxproj 'corrupt-generated-project'",
      configure("$configureCalls -ne 4", "Corrupted generated project reused configure identity"),
      "$ensureBefore = $ensureCalls; $explicit = Join-Path $repoRoot 'explicit-headers'",
      "New-Item -ItemType Directory $explicit | Out-Null; $env:npm_config_nodedir = $explicit",
      configure("$ensureCalls -ne $ensureBefore -or $nodeHeaders -ne $explicit",
        "Explicit Node headers were downloaded or ignored"),
      "$env:npm_config_nodedir = ''; $env:npm_config_target = 'v99.1.0'; $env:npm_config_devdir = Join-Path $repoRoot 'selected-cache'",
      configure("$nodeHeaders -ne (Join-Path $env:npm_config_devdir '99.1.0') -or " +
        "'--target=99.1.0' -notin $configureHeaderArgs", "Selected Node target/cache was not admitted"),
      "$beforeLibraryEdit = $configureCalls; Set-Content (Join-Path $nodeHeaders 'x64\\node.lib') 'changed-node-library'",
      configure("$configureCalls -ne ($beforeLibraryEdit + 1)",
        "Changed Node import library did not invalidate configuration"),
    ].join("\n"), "CONFIGURE_FIXTURE_OK");
  });

  windowsTest("Windows tracker receipts invalidate only matched objects and corrupt outputs", fixture => {
    runBuild(fixture, [
      "$build = Join-Path $fixture 'build'; $logs = Join-Path $build 'Release\\obj\\mom.tlog'",
      "New-Item -ItemType Directory -Force $logs | Out-Null",
      "$a = New-FixtureFile $fixture 'a.cpp' 'a'",
      "$b = New-FixtureFile $fixture 'b.cpp' 'b'",
      "$header = New-FixtureFile $fixture 'shared.inc' 'header'",
      "$secondHeader = New-FixtureFile $fixture 'other.inc' 'other-header'",
      "$oa = New-FixtureFile $build 'Release\\a.obj' 'object-a'",
      "$ob = New-FixtureFile $build 'Release\\b.obj' 'object-b'",
      "Set-Content (Join-Path $logs 'CL.read.1.tlog') @(('^' + $a),$header,('^' + $b),('^' + $a),$secondHeader) -Encoding Unicode",
      "Set-Content (Join-Path $logs 'CL.write.1.tlog') @(('^' + $a),$oa,('^' + $b),$ob) -Encoding Unicode",
      "$rows = @(Get-MomTrackedOutputs $build)",
      "if ($rows.Count -ne 2) { throw 'Tracker did not preserve two independent outputs' }",
      "$sdkDir = Join-Path $build 'toolchains'; New-Item -ItemType Directory $sdkDir | Out-Null",
      "$sdkDll = New-FixtureFile $sdkDir 'victim.dll' 'keep SDK'",
      "Add-Content (Join-Path $logs 'CL.write.1.tlog') $sdkDll -Encoding Unicode",
      "$rows = @(Get-MomTrackedOutputs $build)",
      "if ($rows.Count -ne 2 -or $sdkDll -in @($rows.Path)) { throw 'Tracker admitted an SDK output' }",
      "function Reject-Receipt([string[]]$Paths) {",
      "  $invalid = @($Paths | ForEach-Object { @{Path=$_;Hash='invalid';Inputs=@()} })",
      "  Assert-Rejected { Repair-MomTrackedOutputs @{Outputs=$invalid} $build } \"Invalid receipt admitted: $Paths\"",
      "}",
      "Reject-Receipt @($oa, $sdkDll)",
      "Assert-Fixture ((Get-Content $sdkDll) -eq 'keep SDK') 'Invalid receipt mutated SDK before rejection'",
      "Assert-Fixture ((Get-Content $oa) -eq 'object-a') 'Invalid receipt mutated Release before rejection'",
      "$aRow = @($rows | Where-Object { $_.Path -eq $oa })[0]",
      "if ($header -notin @($aRow.Inputs.Path) -or $secondHeader -notin @($aRow.Inputs.Path)) { throw 'Duplicate tracker roots discarded dependencies' }",
      "$mtime = (Get-Item $header).LastWriteTimeUtc",
      "Set-Content $header 'backdated-header'; (Get-Item $header).LastWriteTimeUtc = $mtime",
      "Repair-MomTrackedOutputs @{Outputs=$rows} $build",
      "if ((Test-Path $oa) -or -not (Test-Path $ob)) { throw 'Dependency edit invalidated wrong objects' }",
      "Set-Content $oa 'rebuilt-object-a'",
      "$rows = @(Get-MomTrackedOutputs $build)",
      "Set-Content $ob 'corrupt-object-b'",
      "Repair-MomTrackedOutputs @{Outputs=$rows} $build",
      "if (-not (Test-Path $oa) -or (Test-Path $ob)) { throw 'Corruption invalidated wrong outputs' }",
      "Set-Content $ob 'rebuilt-object-b'; Remove-Item -LiteralPath $secondHeader",
      "Assert-Rejected { Get-MomTrackedOutputs $build | Out-Null } 'Missing consumed dependency narrowed signed graph'",
      "$outside = New-FixtureFile $fixture 'outside.obj' 'keep'",
      "Reject-Receipt ($build + '\\..\\outside.obj')",
      "if (-not (Test-Path $outside)) { throw 'Unsafe tracker output path was accepted' }",
      "$outsideDir = Join-Path $fixture 'outside'; New-Item -ItemType Directory $outsideDir | Out-Null",
      "$outsideObject = New-FixtureFile $outsideDir 'victim.obj' 'keep'",
      "$junction = Join-Path $build 'Release\\redirected'",
      "New-Item -ItemType Junction -Path $junction -Value $outsideDir | Out-Null",
      "Reject-Receipt (Join-Path $junction 'victim.obj')",
      "if ((Get-Content $outsideObject) -ne 'keep') { throw 'Junction output escaped build ownership' }",
    ].join("\n"), "TRACKER_FIXTURE_OK");
  });

  windowsTest("oneAPI graph refresh clears only local generated Release and refuses nested junctions", fixture => {
    runBuild(fixture, String.raw`
Set-Location $fixture
$build = Join-Path $fixture 'build'
$expectedBuild = [IO.Path]::GetFullPath((Join-Path (Get-Location).ProviderPath 'build'))
Assert-Fixture ($build -eq $expectedBuild) "fixture build identity changed: expected=$expectedBuild actual=$build"
$release = Join-Path $build 'Release'
New-Item -ItemType Directory -Force (Join-Path $release 'obj/old-target') | Out-Null
Set-Content (Join-Path $release 'obj/old-target/orphan.obj') 'obsolete object'
Set-Content (Join-Path $release 'obj/old-target/orphan.tlog') 'obsolete tracker'
$preserved = @('.incremental/sycl-dpcpp-cuda','compilers/preserved','cutlass','.acpp')
foreach ($leaf in $preserved) {
  New-Item -ItemType Directory -Force (Join-Path $build $leaf) | Out-Null
  Set-Content (Join-Path $build "$leaf/marker") 'preserve'
}
Clear-MomMsbuildRelease $build
Assert-Fixture (-not (Test-Path -LiteralPath $release)) 'generated Release retained'
foreach ($leaf in $preserved) {
  Assert-Fixture ((Get-Content (Join-Path $build "$leaf/marker")) -eq 'preserve') 'unrelated tree removed'
}
$outside = Join-Path $fixture 'outside'
New-Item -ItemType Directory -Force $outside, (Join-Path $release 'obj') | Out-Null
Set-Content (Join-Path $outside 'marker') 'outside'
Set-Content (Join-Path $release 'retained.obj') 'release preflight'
New-Item -ItemType Junction -Path (Join-Path $release 'obj/redirected') -Value $outside | Out-Null
Assert-Rejected { Clear-MomMsbuildRelease $build } 'nested junction admitted'
Assert-Fixture ((Get-Content (Join-Path $outside 'marker')) -eq 'outside') 'junction target removed'
Assert-Fixture ((Get-Content (Join-Path $release 'retained.obj')) -eq 'release preflight') 'preflight partially deleted Release'
Assert-Rejected { Clear-MomMsbuildRelease $outside } 'foreign build root admitted'
Assert-Fixture ((Get-Content (Join-Path $outside 'marker')) -eq 'outside') 'foreign output removed'
`, "MSBUILD_RETENTION_FIXTURE_OK", { setup: loadCache });
  });

  windowsTest("Windows staging rejects root and restored destination junctions before mutation", fixture => {
    const admission = source.slice(source.indexOf("$platformRoot ="), source.indexOf("function Resolve-RepoPath"));
    const publishStart = source.indexOf("$windowsBuild = Join-Path $platformRoot 'win'");
    const publication = source.slice(publishStart, source.indexOf("\n  }\n}", publishStart));
    assert(admission.includes("Assert-MomBuildArtifactPath"));
    assert(publication.includes("Assert-MomBuildOutputTree"));
    runBuild(fixture, String.raw`
foreach ($kind in @('ordinary','root-junction')) {
  $repo = Join-Path $fixture $kind
  $outside = Join-Path $fixture "outside-$kind"
  New-Item -ItemType Directory -Force $repo, (Join-Path $outside 'win') | Out-Null
  Set-Content (Join-Path $outside 'win/sentinel') 'external'
  if ($kind -eq 'root-junction') { New-Item -ItemType Junction -Path (Join-Path $repo 'build') -Value $outside | Out-Null }
  else { New-Item -ItemType Directory (Join-Path $repo 'build') | Out-Null }
  $rejected = $false
  try { & ([scriptblock]::Create(${psQuote(admission)})) } catch { $rejected = $true }
  Assert-Fixture ($rejected -eq ($kind -eq 'root-junction')) 'initial root admission changed'
  Assert-Fixture ((Get-Content (Join-Path $outside 'win/sentinel')) -eq 'external') 'external root mutated'
  Assert-Fixture (-not (Test-Path (Join-Path $repo 'build-platforms-hold'))) 'root staged before validation'
}
foreach ($kind in @('ordinary','destination-junction','nested-junction')) {
  $platformRoot = Join-Path $fixture "publish-$kind"
  $outside = Join-Path $fixture "outside-publish-$kind"
  $completedBuild = Join-Path $fixture "completed-$kind"
  New-Item -ItemType Directory -Force $platformRoot, $outside, $completedBuild | Out-Null
  Set-Content (Join-Path $outside 'sentinel') 'external'
  Set-Content (Join-Path $completedBuild 'new-output') 'pending'
  $destination = Join-Path $platformRoot 'win'
  if ($kind -eq 'destination-junction') { New-Item -ItemType Junction -Path $destination -Value $outside | Out-Null }
  else {
    New-Item -ItemType Directory $destination | Out-Null
    Set-Content (Join-Path $destination 'old-output') 'retained'
    if ($kind -eq 'nested-junction') { New-Item -ItemType Junction -Path (Join-Path $destination 'nested') -Value $outside | Out-Null }
  }
  $rejected = $false
  try { & ([scriptblock]::Create(${psQuote(publication)})) } catch { $rejected = $true }
  Assert-Fixture ($rejected -eq ($kind -ne 'ordinary')) 'restored destination admission changed'
  Assert-Fixture ((Get-Content (Join-Path $outside 'sentinel')) -eq 'external') 'external destination mutated'
  if ($rejected) {
    Assert-Fixture ((Get-Content (Join-Path $completedBuild 'new-output')) -eq 'pending') 'pending tree moved before validation'
    if ($kind -eq 'nested-junction') { Assert-Fixture ((Get-Content (Join-Path $destination 'old-output')) -eq 'retained') 'destination partially deleted' }
  } else { Assert-Fixture ((Get-Content (Join-Path $destination 'new-output')) -eq 'pending') 'ordinary publication failed' }
}
`, "STAGING_BOUNDARY_FIXTURE_OK", { setup: loadCache });
  });

  for (const [ failure, failureAnchor ] of [
    [ "none" ], [ "compile" ],
    [ "after-root-staging", "$savedWindowsBuild = Join-Path $platformsHold 'win'" ],
    [ "after-win-restore", "Move-Item -LiteralPath $savedWindowsBuild $platformRoot" ],
  ]) {
    windowsTest(`Windows orchestration restores objects and the other platform after ${failure}`, fixture => {
      const dir = copyBuildScripts(fixture);
      fs.mkdirSync(path.join(fixture, "build/win/Release"), { recursive: true });
      if (failureAnchor) {
        assert.equal(source.split(failureAnchor).length, 2, "Failure injection must target exactly one staging operation");
      }
      const preservedWindows = {
        "build/win/obj/input.obj": "object",
        "build/win/obj/input.tlog": "tracker-log",
        "build/win/.incremental/oneapi/configure.json": "configure-receipt",
        "build/win/compilers/preserved/sycl.dll": "other-worker",
      };
      writeFiles(fixture, {
        ...preservedWindows,
        "build/lin/marker": "linux",
        "scripts/windows-dll-deps.ps1": [
          "function Copy-MominerOptionalRuntimeFiles {",
          "  param([string]$PackageDir, [string[]]$SourceRoots)",
          "  if ($PackageDir -eq (Join-Path $out 'oneapi')) { if ($SourceRoots.Count -ne 1 -or $SourceRoots[0] -ne (Join-Path $repo 'fixture-oneapi-bin')) { throw 'Unexpected fixture oneAPI runtime export' }; return }",
          "  if ($PackageDir -eq (Join-Path $out 'dpcpp-opencl')) { Set-Content (Join-Path $PackageDir 'portable-runtime.dll') 'fixture-runtime'; return }",
          "  throw 'Unexpected fixture runtime export'",
          "}",
          "function Copy-MominerDllClosure {",
          "  param([string]$PackageDir, [string[]]$EntryPaths)",
          "  if ($PackageDir -notin @((Join-Path $out 'oneapi'), (Join-Path $out 'dpcpp-opencl')) -or $EntryPaths.Count -ne 2) { throw 'Unexpected fixture DLL closure' }",
          "  foreach ($entry in $EntryPaths) { if (-not (Test-Path -LiteralPath $entry -PathType Leaf)) { throw 'Missing fixture runtime entry' } }",
          "}",
        ].join("\n"),
        "scripts/windows-install-helpers.ps1":
          "function Get-MominerOneApiBinDirs { Join-Path $repo 'fixture-oneapi-bin' }\nfunction Test-MomDpcppToolchain([string]$Root) { return $true }\n",
        "scripts/build-windows-multicompiler.ps1": failureAnchor
          ? source.replace(failureAnchor, () => failureAnchor + "\n  throw 'Fixture staging failure'") : source,
        "scripts/build-windows.ps1": [
          "$ErrorActionPreference = 'Stop'",
          "if ($env:MOM_FIXTURE_SCOPE -eq 'portable') { throw 'Portable scope invoked the CPU node-gyp builder' }",
          "if (-not (Test-Path 'build\\obj\\input.obj')) { throw 'Object tree was not restored' }",
          "if (Test-Path 'build\\win') { throw 'Nested source-relative build tree' }",
          "Set-Content build\\Release\\mom.node 'current-host'",
          "Set-Content build\\Release\\sycl.dll 'current-oneapi'",
          ...(failure === "compile" ? [ "throw 'Fixture compilation failure'" ] : []),
        ].join("\n"),
        "scripts/build-sycl-cuda-win.ps1": [
          "param([string]$ToolchainDir, [string]$CudaPath, [switch]$PortableOpencl, [string]$OutDir)",
          "if (-not $PortableOpencl -or $OutDir -ne 'build\\.incremental\\sycl-dpcpp-portable') { throw 'Unexpected fixture portable build request' }",
          "New-Item -ItemType Directory -Force (Split-Path -Parent $OutDir) | Out-Null",
          "New-Item -ItemType Directory -Force $OutDir | Out-Null",
          "Set-Content (Join-Path $OutDir 'sycl.dll') 'current-portable'",
        ].join("\n"),
      });
      const multiScript = path.join(dir, "build-windows-multicompiler.ps1");
      const result = runPowerShell(multiScript, [ "-Backend", "intel", "-Compiler", "oneapi" ]);
      assert.equal(result.status === 0, failure === "none", result.stdout + result.stderr);
      if (failureAnchor) { assert.match(result.stdout + result.stderr, /Fixture staging failure/); }
      if (failure === "compile") { assert.match(result.stdout + result.stderr, /Fixture compilation failure/); }
      const read = rel => fs.readFileSync(path.join(fixture, rel), "utf8");
      assertFiles(fixture, { ...preservedWindows, "build/lin/marker": "linux" });
      assertNoStaging(fixture);
      if (failure === "none") {
        const checkOneApi = () => assert.equal(read("build/win/compilers/oneapi/sycl.dll").trim(), "current-oneapi");
        checkOneApi();
        runPowerShellOk(multiScript, [ "-Scope", "cpu" ]);
        assert.equal(read("build/win/Release/mom.node").trim(), "current-host");
        checkOneApi();
        runPowerShellOk(multiScript, [ "-Scope", "portable" ], { env: { ...process.env, MOM_FIXTURE_SCOPE: "portable" }});
        checkOneApi();
        assert.equal(read("build/win/compilers/dpcpp-opencl/sycl.dll").trim(), "current-portable");
        assert.equal(read("build/win/compilers/dpcpp-opencl/portable-runtime.dll").trim(), "fixture-runtime");
        assert(!fs.existsSync(path.join(fixture, "build/win/compilers/dpcpp-opencl/mom.node")));
      }
    });
  }
});
