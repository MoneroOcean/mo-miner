"use strict";

const { test, assert, fs, path, directoryTest, mkdir, tempDir, testThrows, writeFile, spawnSync, assertIncludes,
  assertThrowsEach, fixtureTests, testRejections, repo, assertFields, assertMatches, assertRows, runNode, testRows,
  writeFiles, writeJson, os, plainTempDir } = require("./common/host-test");
const { windowsHostSdkCatalog } = require("../scripts/fetch-native-sdk-sources");
const windowsIntelRuntimeCatalog = require("../runtime/windows-intel-runtime.json");
const { safeRelative, parseIdt, buildMsiFilePaths, parse7zListing, mapSelectedMember, normalizeMsiSource,
  validateMsiMedia, walkTree, addSelectedFile, headerOverlayEntries, prepareWindowsHostSdk,
  defaultWindowsNativeLibraryPolicy } = require("../scripts/prepare-native-windows-sdk");
const { windowsStaticSdkPlan, buildWindowsStaticSdk } = require("../scripts/build-native-windows-sdk");
const { sdkComponents, verifyPreparedSdkSources, sdkPatchScope, validateSourceRoots, sdkSourceEnvironment,
  sdkSourceFiles, verifySdkExport, prepareSdkSources } = require("../scripts/prepare-native-sdk-sources");
const { psQuote, extractBlock } = require("./common/local-native-windows");
const { windows, scriptPath, readScript, buildHelper: helper, buildWorkers, windowsTest, psCommand, runBuild,
  assertBefore } = require("./common/logic-win-scripts");
const windowsCommand = require("../scripts/windows-command");

const lock = windowsHostSdkCatalog();

function table(name, columns, rows) {
  return [ columns.join("\t"), columns.map(() => "s255").join("\t"), `${name}\t${columns[0]}`, ...rows.map(row => row.join("\t")), "" ].join("\n");
}

test.describe("Windows host SDK composition", () => {
  test("default MT policy preserves qualified link order and isolates caller mutations", () => {
    const expected = {
      msvcLibraries: [ "libcmt.lib", "libcpmt.lib", "oldnames.lib", "delayimp.lib", "libircmt.lib", "libmmt.lib", "svml_dispmt.lib",
        "libdecimal.lib", "libirc.lib" ],
      ucrtLibraries: [ "libvcruntime.lib", "libucrt.lib" ],
      importLibraries: [ "AdvAPI32.Lib", "Crypt32.Lib", "DbgHelp.Lib", "DnsAPI.Lib", "Gdi32.Lib", "iphlpapi.lib",
        "kernel32.Lib", "ncrypt.lib", "ntdll.lib", "Ole32.Lib", "powrprof.lib", "psapi.lib", "RpcRT4.Lib", "Secur32.Lib",
        "SetupAPI.Lib", "shell32.lib", "ShLwApi.Lib", "User32.Lib", "UserEnv.Lib", "Uuid.Lib", "Version.Lib", "winhttp.lib",
        "WinMM.Lib", "WS2_32.Lib", "WSock32.Lib", "OleAut32.Lib", "cfgmgr32.lib", "runtimeobject.lib" ]
    };
    const first = defaultWindowsNativeLibraryPolicy();
    assert.deepEqual(first, expected);
    const runtimeNames = windowsIntelRuntimeCatalog.libraries.map(row => row.name).sort();
    assert.deepEqual(first.msvcLibraries.slice(4).sort(), runtimeNames);
    first.msvcLibraries.push("unexpected.lib"); first.ucrtLibraries.pop(); first.importLibraries[0] = "mutated.lib";
    assert.deepEqual(defaultWindowsNativeLibraryPolicy(), expected);
  });

  test("safe Windows SDK paths reject traversal, ADS, device names, and ambiguous components", () => {
    assert.equal(safeRelative("Program Files/Windows Kits/10/Include/sdk.h"), "Program Files/Windows Kits/10/Include/sdk.h");
    for (const value of [ "", "/rooted", "../escape", "a/../../escape", "C:/sdk.h", "a:stream", "CON", "dir/NUL.txt", "trailing.", "space ", "a//b", "bad\nname" ]) {
      assert.throws(() => safeRelative(value));
    }
  });

  test("standard MSI Directory/Component/File tables preserve the x64 payload of an x86-labelled package", () => {
    const dirs = table("Directory", [ "Directory", "Directory_Parent", "DefaultDir" ], [
      [ "TARGETDIR", "", "SourceDir" ], [ "ProgramFilesFolder", "TARGETDIR", "." ],
      [ "WindowsKitsParent", "ProgramFilesFolder", "WIN~1|Windows Kits" ], [ "Win10", "WindowsKitsParent", "10:unused-source" ],
      [ "Lib", "Win10", "Lib" ], [ "Version", "Lib", "10.0.26100.0" ], [ "Um", "Version", "um" ], [ "X64", "Um", "x64" ]
    ]);
    const components = table("Component", [ "Component", "ComponentId", "Directory_", "Attributes", "Condition", "KeyPath" ],
      [[ "C1", "{00000000-0000-0000-0000-000000000001}", "X64", "0", "", "F1" ]]);
    const files = table("File", [ "File", "Component_", "FileName", "FileSize", "Version", "Language", "Attributes", "Sequence" ],
      [[ "F1", "C1", "AdvAPI32.Lib", "42", "", "", "0", "1" ]]);
    const projection = buildMsiFilePaths(dirs, components, files);
    assert.equal(projection.expandedBytes, 42);
    assert.equal(projection.rows[0]?.relative, "SourceDir/Windows Kits/10/Lib/10.0.26100.0/um/x64/AdvAPI32.Lib");

    // This package is named x86 by its installer, but the fixed lock intentionally selects its x64 subtree.
    const source = normalizeMsiSource(projection.rows[0].relative);
    const selection = lock.selections.find(row => row.package === "windows-sdk-store-libs-x86");
    assert.ok(selection);
    assert.equal(source, "Program Files/Windows Kits/10/Lib/10.0.26100.0/um/x64/AdvAPI32.Lib");
    assert.equal(mapSelectedMember(selection, source), "sdk/lib/um/AdvAPI32.Lib");
  });

  test("MSI table parser rejects malformed rows, duplicate paths, and directory cycles", () => {
    assert.throws(() => parseIdt("File\tName\n", "File"));
    const dirs = table("Directory", [ "Directory", "Directory_Parent", "DefaultDir" ], [
      [ "TARGETDIR", "", "SourceDir" ], [ "A", "B", "a" ], [ "B", "A", "b" ]
    ]);
    const components = table("Component", [ "Component", "Directory_" ], [[ "C1", "TARGETDIR" ]]);
    const files = table("File", [ "File", "Component_", "FileName", "FileSize", "Sequence" ], [[ "F1", "C1", "x", "1", "1" ]]);
    assert.throws(() => buildMsiFilePaths(dirs, components, files), /cyclic/);
    const duplicateFiles = table("File", [ "File", "Component_", "FileName", "FileSize", "Sequence" ], [
      [ "F1", "C1", "same.h", "1", "1" ], [ "F2", "C1", "SAME.H", "1", "2" ]
    ]);
    const goodDirs = table("Directory", [ "Directory", "Directory_Parent", "DefaultDir" ], [[ "TARGETDIR", "", "SourceDir" ]]);
    assert.throws(() => buildMsiFilePaths(goodDirs, components, duplicateFiles), /Duplicate/);
  });

  test("Media table rows must bind each external cabinet to the fixed MSI relation", () => {
    const msiKey = "windows-sdk-onecore-headers-x86";
    const relations = lock.msiCabinets[msiKey];
    assert.ok(relations?.length);
    const mediaRows = relations.map((relation, index) => {
      const cabinet = lock.cabinets[relation.cabinet];
      assert.ok(cabinet);
      return [ relation.diskId, String(index + 1), "", cabinet.vendorFileName, "", "" ];
    });
    const media = table("Media", [ "DiskId", "LastSequence", "DiskPrompt", "Cabinet", "VolumeLabel", "Source" ], mediaRows);
    const files = [{ file: "F1", relative: "SourceDir/Windows Kits/a.h", bytes: 1, sequence: 1 }];
    assert.equal(validateMsiMedia(media, msiKey, lock, files).length, relations.length);
    const firstRelation = relations[0];
    assert.ok(firstRelation);
    const firstCabinet = lock.cabinets[firstRelation.cabinet];
    assert.ok(firstCabinet);
    const firstName = firstCabinet.vendorFileName.replace(/\\/g, "/").split("/").at(-1);
    assert.ok(firstName);
    assert.throws(() => validateMsiMedia(media.replace(firstName, "unlocked.cab"), msiKey, lock, files), /lock|cabinet/i);
  });

  test("bounded 7-Zip listing parser accepts ZIP and signed-tail CAB shapes but rejects unsafe members", () => {
    const zip = [
      "Path = /tmp/package.vsix", "Type = zip", "Physical Size = 102", "Tail Size = 0", "",
      "Path = Contents/VC/include/a.h", "Folder = -", "Size = 2", "Packed Size = 2", ""
    ].join("\n");
    assert.equal(parse7zListing(zip, "zip").expandedBytes, 2);
    const cab = [
      "Path = /tmp/selected.cab", "Type = cab", "Physical Size = 93008", "Tail Size = 10672", "",
      "Path = Installers/member.bin", "Size = 103680", "Packed Size = 1", "Attributes = A", ""
    ].join("\n");
    assert.equal(parse7zListing(cab, "cab").expandedBytes, 103680);
    assert.throws(() => parse7zListing(zip.replace("Contents/VC/include/a.h", "../escape.h"), "zip"), /Unsafe/);
    assert.throws(() => parse7zListing(zip + "\nPath = contents/vc/INCLUDE/A.H\nFolder = -\nSize = 2\nPacked Size = 2\n", "zip"), /Duplicate/);
    assert.throws(() => parse7zListing(zip.replace("Folder = -", "Folder = -\nSymbolic Link = "), "zip"), /link/i);
  });

  test("fixed lock maps one-file CRT support selectors to the expected output roots", () => {
    const oldnames = lock.selections.find(row => row.destinationPrefix === "msvc/lib/oldnames.lib");
    const comsuppw = lock.selections.find(row => row.destinationPrefix === "msvc/lib/comsuppw.lib");
    const delayimpRows = lock.selections.filter(row => row.destinationPrefix === "msvc/lib/delayimp.lib");
    assert.ok(oldnames && comsuppw);
    assert.equal(delayimpRows.length, 1);
    const delayimp = delayimpRows[0]; assert.ok(delayimp);
    assert.deepEqual(delayimp, { package: "vc-crt-x64-store",
      sourcePrefix: "Contents/VC/Tools/MSVC/14.44.35207/lib/x64/delayimp.lib",
      destinationPrefix: "msvc/lib/delayimp.lib", kind: "file" });
    assert.equal(mapSelectedMember(oldnames, oldnames.sourcePrefix), "msvc/lib/oldnames.lib");
    assert.equal(mapSelectedMember(comsuppw, comsuppw.sourcePrefix), "msvc/lib/comsuppw.lib");
    assert.equal(mapSelectedMember(comsuppw, "Contents/VC/Tools/MSVC/14.44.35207/lib/x64/other.lib"), null);
    assert.equal(mapSelectedMember(delayimp, delayimp.sourcePrefix), "msvc/lib/delayimp.lib");
    assert.equal(mapSelectedMember(delayimp, "Contents/VC/Tools/MSVC/14.44.35207/lib/x64/store/delayimp.lib"), null);
  });

  test("selected file composition retains exact duplicates but rejects case and parent-path collisions", t => {
    const root = tempDir(t, "native-win-sdk-test-"), out = mkdir(path.join(root, "sdk")),
      input = writeFile(path.join(root, "input.lib"), "one"), other = writeFile(path.join(root, "other.lib"), "two"),
      claims = new Map(), directories = new Map();
    addSelectedFile(input, out, "lib/one.lib", claims, directories, { package: "a" });
    addSelectedFile(input, out, "lib/one.lib", claims, directories, { package: "b" });
    assert.equal(claims.size, 1);
    assert.equal([ ...claims.values() ][0]?.origins.length, 2);
    assert.throws(() => addSelectedFile(input, out, "LIB/another.lib", claims, directories, { package: "c" }), /case|collision/i);
    const sameMtime = new Date("2020-01-02T03:04:05.000Z");
    fs.utimesSync(input, sameMtime, sameMtime); fs.utimesSync(other, sameMtime, sameMtime);
    assert.equal(fs.statSync(input).size, fs.statSync(other).size);
    assert.equal(fs.statSync(input).mtimeMs, fs.statSync(other).mtimeMs);
    assert.throws(() => addSelectedFile(other, out, "lib/one.lib", claims, directories, { package: "d" }), /Conflicting/);
    assert.throws(() => addSelectedFile(input, out, "lib", claims, directories, { package: "e" }), /collides/);
    const fileClaims = new Map(), fileDirectories = new Map();
    addSelectedFile(input, out, "prefix", fileClaims, fileDirectories, { package: "a" });
    assert.throws(() => addSelectedFile(input, out, "prefix/child.lib", fileClaims, fileDirectories, { package: "b" }), /collision/i);
  });

  test("selected header output is stable across source modes and mtimes", t => {
    const root = tempDir(t, "native-win-sdk-metadata-"), payload = "same header bytes\n",
      sourceA = writeFile(path.join(root, "a.h"), payload, 0o444),
      sourceB = writeFile(path.join(root, "b.h"), payload, 0o644);
    fs.utimesSync(sourceA, new Date("2020-01-02T03:04:05.000Z"), new Date("2020-01-02T03:04:05.000Z"));
    fs.utimesSync(sourceB, new Date("2024-05-06T07:08:09.000Z"), new Date("2024-05-06T07:08:09.000Z"));
    const snap = file => { const s = fs.statSync(file); return { bytes: fs.readFileSync(file), mode: s.mode & 0o777, mtimeMs: s.mtimeMs }; };
    const before = [ sourceA, sourceB ].map(snap);
    assert.notEqual(before[0]?.mtimeMs, before[1]?.mtimeMs);
    assert.notEqual(before[0]?.mode, before[1]?.mode);
    const outputs = [ "out-a", "out-b" ].map(name => mkdir(path.join(root, name)));
    for (const [ index, source ] of [ sourceA, sourceB ].entries()) {
      addSelectedFile(source, outputs[index], "sdk/include/example.h", new Map(), new Map(), { package: `fixture-${index}` });
    }
    const targets = outputs.map(output => path.join(output, "sdk", "include", "example.h"));
    assert.deepEqual(targets.map(file => fs.readFileSync(file)), [ before[0]?.bytes, before[1]?.bytes ]);
    for (const file of targets) {
      const stat = fs.statSync(file);
      if (process.platform === "win32") { assert.notEqual(stat.mode & 0o200, 0); } else { assert.equal(stat.mode & 0o777, 0o644); }
      assert.equal(stat.mtimeMs, 0);
    }
    assert.deepEqual([ sourceA, sourceB ].map(snap), before);
  });

  directoryTest("extracted tree refuses links and special files", "native-win-sdk-tree-", (root) => {
    writeFile(path.join(root, "include/ok.h"), "ok");
    assert.equal(walkTree(root).files.length, 1);
    try { fs.symlinkSync("ok.h", path.join(root, "link.h")); } catch (error) { if (process.platform !== "win32") { throw error; } return; }
    assert.throws(() => walkTree(root), /link|special/i);
  });

  testThrows("preparation fails closed before touching paths without build-only Linux authorization",
    () => prepareWindowsHostSdk("/does/not/exist", "/tmp/unused-native-sdk", {}), /MOM_AOT_BUILD_ONLY/);

  test("header overlays use the existing physical spelling of same-byte case aliases", t => {
    const root = tempDir(t, "native-win-sdk-overlay-"), out = mkdir(path.join(root, "sdk")),
      input = writeFile(path.join(root, "input.h"), "header"), claims = new Map(), directories = new Map();
    for (const [ dest, pkg ] of [[ "msvc/include/Existing.h", "first" ], [ "msvc/include/EXISTING.H", "duplicate" ], [ "msvc/lib/support.lib", "library" ]]) {
      addSelectedFile(input, out, dest, claims, directories, { package: pkg });
    }
    const overlay = headerOverlayEntries([ ...claims.values() ], out);
    assert.equal(overlay.length, 1);
    assert.equal(overlay[0]?.name, "/mom-sdk/msvc/include/Existing.h");
    assert.equal(fs.readFileSync(overlay[0]["external-contents"], "utf8"), "header");
  });
});

const components = sdkComponents("windows");
const { windowsToolEnvironment, windowsIntelRuleOverride } = require("../scripts/build-native-windows-controller");
const { windowsControllerConfig } = require("./common/local-native-windows");

function fixture() {
  const root = "/sdk fixture/space", config = windowsControllerConfig(root);
  delete config.tools.llvmObjdump;
  config.tools.clangCl = path.join(root, "bin/clang-cl");
  config.tools.llvmReadobj = path.join(root, "bin/llvm-readobj");
  const roots = Object.fromEntries(Object.keys(components).map(name => [ name, path.join(root, "source/" + name) ]));
  return { config, roots };
}

const sdkTest = fixtureTests({}, fixture);

test.describe("Native Windows static SDK build recipe", { skip: process.platform !== "linux" && "Linux cross-build recipe" }, () => {
  sdkTest("the static SDK builds only the original runtime and adapter targets", f => {
    const plan = windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new output", 2);
    assert.deepEqual(plan.targets, [ "mom-static-dpcpp-libs", "ur_adapter_cuda", "ur_adapter_level_zero",
      "ur_adapter_level_zero_v2", "ur_adapter_opencl", "ze_loader", "umf", "umf_ba", "umf_coarse",
      "umf_utils", "hwloc" ]);
    assert.equal(plan.artifacts.length, 15);
    assertIncludes(plan.artifacts, [ "lib/level_zero_utils.lib", "opencl-icd-loader/OpenCL.lib" ]);
    assert.deepEqual(plan.compile.slice(-3), [ "--", "-k", "0" ]);
  });
  sdkTest("host selection requires a boolean and rejects a stale archive argument", f => {
    assertThrowsEach(value => windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/out", 2, value),
      [ "/compiler/private.lib", "true", 1, null ], /Windows SDK build/);
  });
  sdkTest("cross compilation uses the explicit tools and static CRT without host-ABI defaults", f => {
    const plan = windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new output", 2);
    assert.match(plan.toolchain, /CMAKE_SYSTEM_NAME Windows/); assert.match(plan.toolchain, /CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded/);
    assert.ok(plan.toolchain.includes(f.config.tools.clangCl)); assert.match(plan.toolchain, /--target=x86_64-pc-windows-msvc/);
    assert.match(plan.toolchain, /-nostdinc/); assert.doesNotMatch(plan.toolchain, /\/MD|native-cuda-adapter\.js|\/home\/sap\/cache/);
  });
  sdkTest("Intel host compiler selection leaves auxiliary LLVM tools on their explicit SDK", f => {
    f.config.tools.clangCl = "/intel/bin/icx-cl";
    const plan = windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new output", 2);
    assert.equal(plan.compilerTools.CMAKE_CXX_COMPILER, "/intel/bin/icx-cl");
    for (const [ key, name ] of Object.entries({ CMAKE_RC_COMPILER: "llvm-rc", CMAKE_MT: "llvm-mt", CMAKE_AR: "llvm-lib", CMAKE_RANLIB: "llvm-ranlib" })) {
      assert.equal(Reflect.get(plan.compilerTools, key), path.join(path.dirname(f.config.tools.llvmReadobj), name));
    }
    assert.doesNotMatch(plan.toolchain, /\/intel\/bin\/llvm-/);
  });
  sdkTest("runtime and compiler SDKs share the same Intel archive/link rules", f => {
    const plan = windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new output", 2);
    assert.equal(plan.ruleOverride, "/new output/intel-link-rules.cmake");
    assert.equal(plan.ruleOverrideText, windowsIntelRuleOverride(plan.definitions.CMAKE_EXE_LINKER_FLAGS,
      [ ...f.config.windowsSdk.msvcLibraries, ...f.config.windowsSdk.ucrtLibraries, ...f.config.windowsSdk.importLibraries ]));
    assertIncludes(plan.toolchain, [ "CMAKE_USER_MAKE_RULES_OVERRIDE_C ", "CMAKE_USER_MAKE_RULES_OVERRIDE_CXX " ]);
  });
  testRejections("Intel linker rules reject injected flags, malformed archives and oversized selections",
    ([ flags, libs ]) => windowsIntelRuleOverride(flags, libs), () => [
      [ "/libpath:/sdk;set(BAD)", []], [ "/sdk]==]", []], [ "/sdk\n/other", []], [ "x".repeat(65537), []],
      [ "/libpath:/sdk", [ "/sdk/libcmt.lib;set(BAD)" ]], [ "", [ "/sdk/]==]/libcmt.lib" ]],
      [ "/machine:x64", [ "/sdk/library.a" ]], [ "", [ "relative.lib" ]], [ "", Array(513).fill("/sdk/libcmt.lib") ],
    ], /literal flags/);
  test("only Intel uses direct LLD and llvm-lib with exact archive order, case and unchanged source operands", t => {
    const probe = spawnSync("cmake", [ "--version" ], { encoding: "utf8" });
    if (probe.status !== 0) { return t.skip("CMake unavailable for compiler-free rules fixture"); }
    const root = tempDir(t, "mom-windows-rules-"), rules = path.join(root, "rules.cmake"),
      script = path.join(root, "test.cmake"), include = `include("${rules}")`,
      archives = [ "/sdk one/Kernel32.Lib", "/sdk two/kernel32.lib", "/sdk one/libcmt.lib" ],
      flags = '/machine:x64 /libpath:"/sdk one"', override = windowsIntelRuleOverride(flags, archives);
    assert.doesNotMatch(override, /set\s*\(\s*CMAKE_C(?:XX)?_COMPILER_ID|SKIP_C(?:XX)?_COMPILER|vs_link_exe|llvm-mt/i);
    fs.writeFileSync(rules, override);
    fs.writeFileSync(script, [
      'set(CMAKE_C_COMPILER_ID "Clang")', 'set(CMAKE_CXX_COMPILER_ID "Clang")',
      'set(CMAKE_C_LINK_EXECUTABLE "original")', include,
      'if(NOT CMAKE_C_LINK_EXECUTABLE STREQUAL "original")', 'message(FATAL_ERROR "Non-Intel rules changed")', "endif()",
      'set(CMAKE_C_COMPILE_OBJECT "cc <FLAGS> -c <SOURCE>")',
      'set(CMAKE_CXX_COMPILE_OBJECT "cxx <FLAGS> -c <SOURCE>")',
      ...[ "C", "CXX" ].flatMap(lang => [
        `set(CMAKE_${lang}_STANDARD_LIBRARIES_INIT implicit.lib)`,
        `set(CMAKE_${lang}_LINKER_WRAPPER_FLAG /Qoption,link,)`,
      ]),
      'set(CMAKE_CXX_COMPILER_ID "IntelLLVM")', include, include,
      // CMake clears standard libraries during ABI detection. The link rule must retain the selected CRT.
      'set(CMAKE_C_STANDARD_LIBRARIES "")', 'set(CMAKE_CXX_STANDARD_LIBRARIES "")',
      ...[ "C", "CXX" ].flatMap(lang => [
        `message(STATUS "${lang} compile=\${CMAKE_${lang}_COMPILE_OBJECT}")`,
        `message(STATUS "${lang} link=\${CMAKE_${lang}_LINK_EXECUTABLE}")`,
        `message(STATUS "${lang} archive=\${CMAKE_${lang}_CREATE_STATIC_LIBRARY}")`,
        `if(CMAKE_${lang}_STANDARD_LIBRARIES_INIT OR CMAKE_${lang}_LINKER_WRAPPER_FLAG)`,
        '  message(FATAL_ERROR "Unexpected driver defaults")', "endif()",
      ]),
      `if(NOT CMAKE_EXE_LINKER_FLAGS_INIT STREQUAL [[${flags}]])`,
      '  message(FATAL_ERROR "Linker flags changed")', "endif()",
    ].join("\n"));
    const result = spawnSync("cmake", [ "-P", script ], { encoding: "utf8", timeout: 10000 });
    assert.equal(result.status, 0, result.stdout + result.stderr);
    const exactCase = archives.map(file => `"${file}"`).join(" ");
    for (const [ lang, cc ] of [[ "C", "cc" ], [ "CXX", "cxx" ]]) {
      assert.ok(result.stdout.includes(`${lang} compile=${cc} <FLAGS> -c <SOURCE>`));
      const link = result.stdout.split("\n").find(line => line.includes(`${lang} link=<CMAKE_LINKER>`));
      assert.ok(link?.includes("/out:<TARGET>") && link.includes(`<CMAKE_${lang}_LINK_FLAGS>`));
      assert.equal(link.split(exactCase).length, 2);
      assert.ok(result.stdout.includes(`${lang} archive=<CMAKE_AR> /NOLOGO /out:<TARGET> <LINK_FLAGS> <OBJECTS>`));
    }
  });
  sdkTest("paths with spaces stay literal CMake and compiler tokens", f => {
    const plan = windowsStaticSdkPlan(f.roots, f.config, "/dpcpp path", "/cuda path", "/new output", 2);
    assertIncludes(plan.toolchain, [ "[==[/sdk fixture/space/bin/clang-cl]==]", '"-I/cuda path/include"' ]);
    assert.ok(plan.configure.includes("-B")); assert.ok(plan.configure.includes("/new output/build"));
  });
  sdkTest("CMake interpolation, list separators and control characters cannot alter selected roots", f => {
    assertThrowsEach(root => windowsStaticSdkPlan(f.roots, f.config, root, "/cuda", "/new", 2),
      [ "relative", "/bad;extra", "/bad" + String.fromCharCode(36) + "{OTHER}", "/bad\nroot", '/bad"root', "/bad\\root" ], /literal absolute/);
  });
  sdkTest("parallelism remains explicit and bounded", f => {
    for (const jobs of [ 0, 17, 1.5, NaN, Infinity ]) { assert.throws(() => windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new", jobs), /jobs/); }
    for (const jobs of [ 1, 2, 16 ]) { assert.ok(windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new", jobs).compile.includes(String(jobs))); }
  });
  sdkTest("the existing OS-only descriptor policy rejects application-DLL allowances", f => {
    f.config.windowsSdk.allowedImports.push("node.dll");
    assert.throws(() => windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new", 2), /ordinary system DLLs/);
  });
  sdkTest("all prepared source roots remain explicit in the actual configure command", f => {
    const plan = windowsStaticSdkPlan(f.roots, f.config, "/dpcpp", "/cuda", "/new", 2);
    for (const root of Object.values(f.roots)) { assert.ok(plan.configure.some(arg => arg.endsWith("=" + root))); }
    assertIncludes(plan.configure, [ "-DMOM_DPCPP_CUDA_SDK=/cuda", "-DMOM_DPCPP_SDK=/dpcpp" ]);
  });
  test("shared environment admission strips ABI overrides without changing the parent", () => {
    const before = { PATH: "/bin", INCLUDE: "bad", LIB: "bad", CL: "/MD", CXXFLAGS: "bad" }, env = windowsToolEnvironment(before);
    assert.deepEqual(env, { PATH: "/bin" }); assert.equal(before.CL, "/MD");
  });
  testThrows("a build cannot mutate outputs without explicit build-only admission",
    () => buildWindowsStaticSdk("/missing", "/missing", "/missing", "/missing", "/missing", {}), /MOM_AOT_BUILD_ONLY/);
  directoryTest("an incomplete receipt cannot select an empty source-verification recipe", "mom-sdk-receipt-", (root) => {
    const file = path.join(root, "sources.json"), prepared = Object.fromEntries(Object.keys(components).map(name => [ name, {}]));
    for (const value of [{}, { version: 1, status: "FAIL", prepared, compiled: false }, { version: 1, status: "PASS", prepared, compiled: false, recipe: { files: {}, graph: {}}}]) {
      fs.writeFileSync(file, JSON.stringify(value)); assert.throws(() => verifyPreparedSdkSources(file, "windows"), /source cohort|source inputs are stale/);
    }
  });
  directoryTest("the Windows OpenCL binding is staged before the compiler sees its source path", "mom-opencl-binding-stage-", (root) => {
    const sourceRoot = path.join(root, "source"), source = path.join(sourceRoot, "tests/reference/native-opencl-binding.cpp");
    const headers = path.join(root, "headers"), build = path.join(root, "build"), input = "int answer() { return 42; }\n";
    fs.mkdirSync(path.dirname(source), { recursive: true }); fs.mkdirSync(headers); fs.writeFileSync(source, input);
    const cmakeSource = fs.readFileSync(path.join(__dirname, "native/dpcpp-static/CMakeLists.txt"), "utf8");
    const blockStart = cmakeSource.indexOf("if(MOM_DPCPP_OPENCL_SOURCE)", cmakeSource.indexOf("add_custom_target(mom-static-dpcpp-libs"));
    const blockEnd = cmakeSource.indexOf("\n  endif()", blockStart);
    assert.ok(blockStart >= 0 && blockEnd > blockStart, "Windows OpenCL binding CMake block exists");
    const block = cmakeSource.slice(blockStart, blockEnd + "\n  endif()".length), dollar = String.fromCharCode(36);
    assert.match(block, /configure_file\("\$\{MOM_SOURCE_REPO\}\/tests\/reference\/native-opencl-binding\.cpp"\s+"\$\{CMAKE_CURRENT_BINARY_DIR\}\/native-opencl-binding\.cpp" COPYONLY\)/);
    assert.match(block, /add_executable\(native-opencl-binding-static "\$\{CMAKE_CURRENT_BINARY_DIR\}\/native-opencl-binding\.cpp"\)/);
    assert.match(block, /target_link_libraries\(native-opencl-binding-static PRIVATE ur_adapter_opencl OpenCL\)/);
    const cmakeLists = path.join(root, "CMakeLists.txt");
    fs.writeFileSync(cmakeLists, [
      "cmake_minimum_required(VERSION 3.20)", "project(staged_binding CXX)",
      "add_library(ur_adapter_opencl INTERFACE)", "add_library(OpenCL INTERFACE)",
      "add_custom_target(mom-static-dpcpp-libs)",
      "set(MOM_DPCPP_OPENCL_SOURCE TRUE)", `set(MOM_SOURCE_REPO "${sourceRoot.replaceAll("\\", "/")}")`,
      `set(MOM_DPCPP_OPENCL_HEADERS "${headers.replaceAll("\\", "/")}")`, block,
      "get_target_property(binding_sources native-opencl-binding-static SOURCES)",
      `if(NOT binding_sources STREQUAL "${dollar}{CMAKE_CURRENT_BINARY_DIR}/native-opencl-binding.cpp")`,
      '  message(FATAL_ERROR "binding target does not consume its staged source")', "endif()",
      "get_target_property(binding_links native-opencl-binding-static LINK_LIBRARIES)",
      'if(NOT binding_links STREQUAL "ur_adapter_opencl;OpenCL")',
      '  message(FATAL_ERROR "binding target no longer links the real adapter and OpenCL")', "endif()", "",
    ].join("\n"));
    const result = spawnSync("cmake", [ "-S", root, "-B", build, "-G", "Ninja" ], { encoding: "utf8", timeout: 30000 });
    assert.equal(result.status, 0, result.stdout + result.stderr);
    const staged = path.join(build, "native-opencl-binding.cpp"), buildNinja = fs.readFileSync(path.join(build, "build.ninja"), "utf8");
    assert.equal(fs.readFileSync(staged, "utf8"), input);
    const compileEdge = buildNinja.split("\n").find(line => line.startsWith("build ") && line.includes("native-opencl-binding-static.dir/"));
    assert.ok(compileEdge?.includes(staged), "Ninja compiles the build-tree copy");
    assert.ok(!compileEdge?.includes(source), "Ninja does not pass the root source path to the compiler");
  });
});

const components_2 = sdkComponents("windows");
const { pins } = require("../scripts/native-dpcpp-pins"), { fileHash } = require("../scripts/build-source-inputs");

/** Isolated source fixtures never use installed SDKs, network, compilers, VMs or GPUs. */
function fixture_2(t) {
  const root = tempDir(t, "mom-sdk-sources-"), source = mkdir(path.join(root, "source"));
  return { root, source, output: path.join(root, "output"), roots: Object.fromEntries(Object.keys(components_2).map(key => [ key, source ])) };
}

const sourceTest = fixtureTests({}, fixture_2);

test.describe("Pinned compiler source profiles", () => {
  testRows("compiler profiles share the runtime profiles' original repository pins", [ "linux", "windows" ], (target) => {
    const runtime = sdkComponents(target), compiler = sdkComponents("compiler");
    assert.deepEqual(Object.keys(compiler), [ ...Object.keys(runtime), "vcIntrinsics", "spirvHeaders" ]);
    for (const name of Object.keys(runtime)) { assert.equal(Reflect.get(compiler, name).revision, Reflect.get(runtime, name).revision); }
  });
  test("the shared compiler profile includes original LLVM, Clang and SYCL bodies", () => {
    const c = sdkComponents("compiler").dpcpp;
    for (const name of [ "llvm/lib", "llvm/include", "clang/lib", "clang/include", "clang/examples",
      "sycl/source", "sycl/include", "llvm-spirv", "libdevice" ]) { assert.ok(c.paths.includes(name), name); }
    for (const name of [ "llvm/CMakeLists.txt", "clang/CMakeLists.txt", "sycl/CMakeLists.txt", "LICENSE.TXT", "llvm/LICENSE.TXT", "clang/LICENSE.TXT", "sycl/LICENSE.TXT" ]) { assert.ok(c.leaves.includes(name), name); }
  });
  testRows("compiler preparation applies no runtime patches", () => Object.values(sdkComponents("compiler")),
    (value) => assert.deepEqual(value.patches, []));
  test("unused compiler tests, docs and symlinked ML training utilities stay outside the SDK graph", () => {
    const c = sdkComponents("compiler").dpcpp;
    for (const name of [ "llvm", "clang", "llvm/test", "clang/test", "llvm/docs", "llvm/utils", "llvm/utils/mlgo-utils" ]) { assert.ok(!c.paths.includes(name), name); }
  });
  test("compiler source selections cannot mutate the runtime profile", () => {
    const before = sdkComponents("windows"), c = sdkComponents("compiler"); c.dpcpp.paths.length = 0; c.dpcpp.patches.push("bad");
    assert.deepEqual(sdkComponents("windows"), before); assert.ok(sdkComponents("compiler").dpcpp.paths.includes("clang/lib"));
  });
  test("cross-target and legacy receipts are rejected by verifyPreparedSdkSources", t => {
    const file = path.join(tempDir(t, "mom-sdk-sources-"), "receipt.json");
    for (const [ version, target, requested ] of [
      [ 2, "windows", "compiler" ],
      [ 2, "compiler", "windows" ],
      [ 1, "windows", "windows" ],
      [ 2, "windows", "linux" ],
    ]) {
      writeJson(file, { version, target, status: "PASS" });
      assert.throws(() => verifyPreparedSdkSources(file, requested), /wrong-target/);
    }
  });
  testRows("preparation retains explicit build-only admission before any output", [ "compiler", "linux", "windows" ], (target, t) => {
    const f = fixture_2(t);
    assert.throws(() => prepareSdkSources(target, f.roots, f.output, {}), /MOM_AOT_BUILD_ONLY/);
    assert.equal(fs.existsSync(f.output), false);
  });
  testRejections("host-specific compiler aliases cannot duplicate the shared source profile",
    sdkComponents, [ "linux-compiler", "windows-compiler" ], /full compiler sources/);
  sourceTest("compiler inputs require the original pinned GenX source instead of an implicit fetch", f => {
    const selected = sdkComponents("compiler"), vc = selected.vcIntrinsics; assert.ok(vc);
    assert.equal(vc.revision, "4fc83e12979096db72c129bd432238d5ca397e4d");
    assert.throws(() => validateSourceRoots(f.roots, f.output, selected), /all 10 pinned/);
    assert.equal(Object.keys(validateSourceRoots({ ...f.roots, vcIntrinsics: f.source, spirvHeaders: f.source }, f.output, selected)).length, 10);
  });
  test("SPIR-V translator headers use the original dependency pin and retain license metadata", () => {
    const selected = sdkComponents("compiler"), headers = Reflect.get(selected, "spirvHeaders"); assert.ok(headers);
    assert.equal(headers.revision, "5c50cbd25a40f8b60e44a2ccc2f1ba3c9e0d0299");
    assertFields(headers, { paths: [ "include", "LICENSES" ], leaves: [ "LICENSE", "REUSE.toml" ], patches: []});
  });
});

test.describe("Unified SDK target and provenance boundaries", () => {
  test("Linux and Windows consume exactly the same original pinned repositories", () => {
    const linux = sdkComponents("linux"), windows = sdkComponents("windows");
    assert.deepEqual(Object.keys(linux), Object.keys(windows));
    for (const key of Object.keys(linux)) {
      const a = Reflect.get(linux, key), b = Reflect.get(windows, key);
      assert.equal(a.revision, b.revision); assert.deepEqual(a.paths, b.paths); assert.deepEqual(a.leaves, b.leaves);
    }
  });
  test("Linux keeps original host/adapter patches without Windows build adaptations", () => {
    const c = sdkComponents("linux");
    assert.deepEqual(c.dpcpp.patches, [ "dpcpp-static-adapters.patch", "dpcpp-static-opencl.patch" ]);
    assert.deepEqual(c.umf.patches, [ "umf-static-level-zero.patch" ]); assert.deepEqual(c.openclLoader.patches, []);
    assert.deepEqual(c.levelZero.patches, [ "level-zero-static-complete.patch" ]);
  });
  test("runtime cohorts carry only SYCL/UR sources and apply reviewed patches in full", () => {
    assert.deepEqual(components_2.dpcpp.paths, [ "sycl", "unified-runtime" ]);
    for (const target of [ "linux", "windows", "compiler" ]) { assert.deepEqual(sdkPatchScope(target), []); }
  });
  test("a caller cannot mutate one target's patch policy through another returned plan", () => {
    const c = sdkComponents("linux"); c.dpcpp.patches.push("bad"); c.computeHeaders.paths.length = 0;
    assert.equal(sdkComponents("linux").dpcpp.patches.length, 2);
    assert.deepEqual(sdkComponents("windows").computeHeaders.paths, [ "level_zero/include" ]);
  });
  testRows("unknown targets fail before reading roots, tools, or source receipts", [ "", "win32", "Linux", "other" ], (target) => {
    assert.throws(() => sdkComponents(target), /linux or windows/);
    assert.throws(() => sdkPatchScope(target), /linux or windows/);
    assert.throws(() => prepareSdkSources(target, {}, "/unavailable", {}), /linux or windows/);
    assert.throws(() => verifyPreparedSdkSources("/unavailable", target), /linux or windows/);
  });
  test("the actual CLI requires an explicit target instead of guessing from the build host", () => {
    const result = runNode("scripts/prepare-native-sdk-sources.js", [ "linux" ], { timeout: 5000, env: { ...process.env, PATH: "/unavailable" }});
    assert.equal(result.status, 1); assert.match(result.stderr, /Usage:/); assert.equal(result.stdout, "");
  });
  test("every target's patch syntax remains valid before any original source is modified", () => {
    const patches = new Set([ "linux", "windows" ].flatMap(t => Object.values(sdkComponents(t)).flatMap(c => c.patches)));
    for (const name of patches) {
      const result = spawnSync("git", [ "apply", "--numstat", path.join(repo, "runtime", name) ], { encoding: "utf8", timeout: 5000 });
      assert.equal(result.status, 0, name + ": " + result.stderr);
    }
  });
});

test.describe("Native Windows pinned SDK source preparation", () => {
  test("the eight upstream revisions reuse the existing reviewed source pins", () => {
    assert.equal(Object.keys(components_2).length, 8);
    assert.equal(components_2.dpcpp.revision, pins.source);
    for (const [ key, component ] of Object.entries(components_2)) {
      assert.match(component.revision, /^[0-9a-f]{40}$/);
      if (key !== "dpcpp") { assert.equal(component.revision, Reflect.get(pins, key)); }
    }
  });
  test("the full native loader fixes are part of preparation, not a caller-supplied patch list", () => {
    assert.deepEqual(components_2.dpcpp.patches, [ "dpcpp-static-adapters.patch", "dpcpp-static-windows.patch",
      "dpcpp-static-opencl.patch", "dpcpp-static-windows-cuda.patch" ]);
    assert.deepEqual(components_2.umf.patches, [ "umf-static-level-zero.patch", "umf-static-windows.patch" ]);
    assert.deepEqual(components_2.openclLoader.patches, [ "opencl-static-windows.patch" ]);
  });
  test("the experimental header provider exports only required headers and its license", () => {
    assertFields(components_2.computeHeaders, { paths: [ "level_zero/include" ], leaves: [ "LICENSE.md" ]});
  });
  sourceTest("only a complete fixed-key source-root descriptor is admitted", f => {
    assert.deepEqual(validateSourceRoots(f.roots, f.output), f.roots);
    assertRows([ null, [], "", {}, { ...f.roots, extra: f.source }, { ...f.roots, umf: undefined }], (input) =>
      assert.throws(() => validateSourceRoots(input, f.output)));
    assert.equal(fs.existsSync(f.output), false);
  });
  sourceTest("an existing output is never reused or deleted", f => {
    const evidence = writeFile(path.join(f.output, "evidence"), "keep");
    assert.throws(() => validateSourceRoots(f.roots, f.output), /new absolute output/);
    assert.equal(fs.readFileSync(evidence, "utf8"), "keep");
  });
  sourceTest("outputs inside source repositories are rejected before any mutation", f => {
    const output = path.join(f.source, "build");
    assert.throws(() => validateSourceRoots(f.roots, output), /overlaps/);
    assert.equal(fs.existsSync(output), false);
  });
  test("symlink aliases cannot evade root or output overlap checks", { skip: process.platform === "win32" }, t => {
    const f = fixture_2(t), alias = path.join(f.root, "alias"); fs.symlinkSync(f.source, alias, "dir");
    assert.throws(() => validateSourceRoots({ ...f.roots, umf: alias }, f.output), /real directory/);
    assert.throws(() => validateSourceRoots(f.roots, path.join(alias, "child")), /overlaps/);
  });
  sourceTest("source inventories hash actual bytes and preserve deterministic membership", ({ source }) => {
    const files = writeFiles(source, { "z.h": "before", "nested/a.h": "nested" });
    const before = sdkSourceFiles(source);
    assert.deepEqual(Object.keys(before), [ "nested/a.h", "z.h" ]); assert.equal(before["z.h"], fileHash(files["z.h"]));
    writeFile(files["z.h"], "after"); assert.notDeepEqual(sdkSourceFiles(source), before);
  });
  sourceTest("export verification matches Git's actual blob identity and rejects substituted bytes", f => {
    const file = path.join(f.source, "a.h"); fs.writeFileSync(file, "original\n");
    const result = spawnSync("git", [ "hash-object", file ], { encoding: "utf8", timeout: 5000 }); assert.equal(result.status, 0, result.stderr);
    const tree = "100644 blob " + result.stdout.trim() + "\ta.h\0", files = sdkSourceFiles(f.source);
    verifySdkExport(f.source, files, tree);
    fs.writeFileSync(file, "substitute\n"); assert.throws(() => verifySdkExport(f.source, files, tree), /pinned blob/);
  });
  sourceTest("Git archive exclusions or extra exported files cannot certify a source cohort", f => {
    fs.writeFileSync(path.join(f.source, "extra.h"), "extra");
    assert.throws(() => verifySdkExport(f.source, sdkSourceFiles(f.source), ""), /outside its pinned tree/);
    assert.throws(() => verifySdkExport(f.source, {}, "100644 blob " + "a".repeat(40) + "\tmissing.h\0"), /membership/);
    assert.throws(() => verifySdkExport(f.source, {}, "120000 blob " + "a".repeat(40) + "\tescape\0"), /membership/);
  });
  test("source inventories cannot follow an untracked include link outside the SDK", { skip: process.platform === "win32" }, t => {
    const f = fixture_2(t); fs.symlinkSync(f.root, path.join(f.source, "escape"), "dir");
    assert.throws(() => sdkSourceFiles(f.source), /bounded regular files/);
  });
  sourceTest("a sparse oversized source is rejected before attempting to hash its contents", f => {
    const file = path.join(f.source, "large"); fs.writeFileSync(file, ""); fs.truncateSync(file, (1 << 30) + 1);
    assert.throws(() => sdkSourceFiles(f.source), /bounded regular files/);
  });
  test("parent repository redirects and extraction hooks cannot enter source preparation", () => {
    const input = { PATH: "/bin", GIT_DIR: "/unrelated", GIT_WORK_TREE: "/unrelated", GIT_CONFIG_COUNT: "1", GIT_NO_REPLACE_OBJECTS: "0", TAR_OPTIONS: "--to-command=unrelated" };
    const env = sdkSourceEnvironment(input);
    for (const key of [ "GIT_DIR", "GIT_WORK_TREE", "GIT_CONFIG_COUNT", "TAR_OPTIONS" ]) { assert.equal(env[key], undefined); }
    assert.equal(env.GIT_NO_REPLACE_OBJECTS, "1"); assert.equal(input.GIT_NO_REPLACE_OBJECTS, "0"); assert.equal(env.GIT_NO_LAZY_FETCH, "1");
  });
  test("missing pinned Git objects cannot create a purported source cohort", { skip: process.platform !== "linux" }, t => {
    const f = fixture_2(t); const initialized = spawnSync("git", [ "init", "--quiet", f.source ], { encoding: "utf8", timeout: 5000 }); assert.equal(initialized.status, 0, initialized.stderr);
    assert.throws(() => prepareSdkSources("windows", f.roots, f.output, { PATH: process.env["PATH"], MOM_AOT_BUILD_ONLY: "1" }),
      /source input query failed: dpcpp[\s\S]*source input query failed: emhash[\s\S]*source input query failed: openclHeaders/);
    assert.equal(fs.existsSync(f.output), false);
  });
  test("Windows static UMF opts into one CRT and excludes only native archive resources", () => {
    const patch = fs.readFileSync(path.join(__dirname, "../runtime/umf-static-windows.patch"), "utf8");
    const cmake = fs.readFileSync(path.join(__dirname, "native/dpcpp-static/CMakeLists.txt"), "utf8");
    assert.match(patch, /if\(MOM_STATIC_WINDOWS\)[\s\S]*?\/MT/); assert.match(patch, /if\(NOT MOM_STATIC_WINDOWS\)/);
    assert.match(cmake, /set\(MOM_STATIC_WINDOWS ON CACHE BOOL/); assert.match(cmake, /if\(umf_static_crt EQUAL -1\)/);
    assert.match(patch, /git apply --reverse --check \$\{PROJECT_SOURCE_DIR\}\/cmake\/fix_coverity_issues.patch/);
    assert.match(patch, /if\(NOT UMF_HWLOC_VERIFY_RESULT EQUAL 0\)/);
  });
  test("header-only Windows CUDA adapter builds do not need a compiler version-query stub", () => {
    const patch = fs.readFileSync(path.join(__dirname, "../runtime/dpcpp-static-windows-cuda.patch"), "utf8");
    assert.equal(patch.match(/if\(NOT \(WIN32 AND UR_STATIC_ADAPTER_CUDA AND MOM_STATIC_WINDOWS\)\)/g)?.length, 2);
    const cmake = fs.readFileSync(path.join(__dirname, "native/dpcpp-static/CMakeLists.txt"), "utf8");
    assertMatches(cmake, [ /CUDAToolkit_INCLUDE_DIRS "\$\{MOM_DPCPP_CUDA_SDK\}\/include"/, /CMAKE_MATCH_1 LESS 10010/ ]);
  });
  test("embedded Level Zero keeps vendor diagnostics without promoting them to Clang errors", () => {
    const patch = fs.readFileSync(path.join(__dirname, "../runtime/level-zero-static-windows.patch"), "utf8");
    assert.match(patch, /MOM_EMBEDDED_LEVEL_ZERO AND CMAKE_CXX_COMPILER_ID STREQUAL Clang/);
    assert.doesNotMatch(patch, /\+.*(?:-w|Wno-|WX-)/);
    assert.ok(components_2.levelZero.patches.includes("level-zero-static-windows.patch"));
  });
  test("Windows raw adapter targets cannot dispatch the ELF isolation helpers", () => {
    const cmake = fs.readFileSync(path.join(__dirname, "native/dpcpp-static/CMakeLists.txt"), "utf8");
    assertRows([ "MOM_DPCPP_LEVEL_ZERO_SOURCE", "MOM_DPCPP_CUDA_SDK" ], (option) =>
      assert.ok(cmake.includes(`if(${option} AND NOT WIN32)\n  find_program(MOM_NODE node REQUIRED)`)));
    assert.match(cmake, /elseif\(MOM_DPCPP_LEVEL_ZERO_SOURCE\)[\s\S]*?INTERFACE ur_adapter_level_zero_v2/);
    assert.match(cmake, /elseif\(MOM_DPCPP_CUDA_SDK\)[\s\S]*?INTERFACE ur_adapter_cuda/);
    assert.ok(cmake.includes('target_link_options(LevelZeroLoader INTERFACE "/wholearchive:$<TARGET_FILE:ze_loader>")'));
  });
});

test.describe("Windows incremental builds", { concurrency: false }, () => {
  test("PowerShell 5 build setup replaces inherited module paths before npm handling", () => {
    const source = fs.readFileSync(helper, "utf8");
    const setup = source.slice(source.indexOf("function Initialize-MomBuildEnvironment"));
    const modulePath = assertBefore(setup, "$env:PSModulePath = Join-Path $PSHOME 'Modules'",
      "if (-not $env:npm_package_json)");
    assert.match(setup.slice(0, modulePath), /\$PSVersionTable\.PSVersion\.Major -eq 5/u);
  });

  test("PowerShell 5 module imports work with a poisoned inherited module path", { skip: !windows }, () => {
    const environment = { ...process.env };
    delete environment["npm_package_json"];
    for (const key of Object.keys(environment)) {
      if (key.toUpperCase() === "PSMODULEPATH") { delete environment[key]; }
    }
    environment["PSModulePath"] = "C:\\PowerShell 7\\Modules";
    const command = [
      "$ErrorActionPreference = 'Stop'",
      `. ${psQuote(helper)}`,
      `Initialize-MomBuildEnvironment ${psQuote(repo)}`,
      "if ($PSVersionTable.PSVersion.Major -ne 5) { throw 'Expected Windows PowerShell 5.' }",
      "$expectedModulePath = Join-Path $PSHOME 'Modules'",
      "if (-not [String]::Equals($env:PSModulePath, $expectedModulePath, [StringComparison]::OrdinalIgnoreCase)) { throw 'Windows PowerShell module path was not isolated.' }",
      "$hash = Get-FileHash -LiteralPath (Join-Path $PSHOME 'powershell.exe') -Algorithm SHA256",
      "if ($hash.Hash -notmatch '^[0-9A-F]{64}$') { throw 'Get-FileHash did not return a SHA-256 digest.' }",
      "Write-Output 'WINDOWS_POWERSHELL_MODULE_PATH_ISOLATED'",
    ].join("; ");
    assert.match(psCommand(command, { timeout: 15000, env: environment }), /WINDOWS_POWERSHELL_MODULE_PATH_ISOLATED/u);
  });

  test("MSBuild signs outputs only after complete tracker admission", () => {
    const source = readScript("build-windows.ps1");
    const publish = "Write-MomBuildState $trackedStatePath";
    const coverage = assertBefore(source, "Assert-MomTrackedOutputCoverage $trackedOutputs", publish);
    const beforePublish = source.slice(coverage, source.indexOf(publish));
    assert.match(beforePublish, /catch \{\s+Remove-Item -LiteralPath \$trackedStatePath[^\n]+\n\s+throw/);
    const tracker = readScript("windows-msbuild-cache.ps1");
    const parser = tracker.slice(tracker.indexOf("function Get-MomTrackedOutputs"));
    assertBefore(parser, "Assert-MomBuildOutputTree $release $BuildRoot", "-File -Recurse");
  });

  windowsTest("MSBuild tracker admission rejects missing intermediates and empty inputs before publication", root => {
    const source = readScript("build-windows.ps1").replace(/\r\n/g, "\n");
    const start = source.indexOf("try {\n  $trackedOutputs = @(Get-MomTrackedOutputs");
    const end = source.indexOf("Write-MomBuildState $trackedStatePath", start);
    assert(start >= 0 && end > start, "tracker publication boundary missing");
    const block = source.slice(start, (source + "\n").indexOf("\n", end));
    runBuild(root, String.raw`
$repoRoot = $fixture
$canonicalRoot = [IO.Path]::GetFullPath($repoRoot)
if ($canonicalRoot -ne $repoRoot) { throw "fixture root identity changed: expected=$repoRoot actual=$canonicalRoot" }
$build = Join-Path $repoRoot 'build'
$release = Join-Path $build 'Release'
$logs = Join-Path $release 'obj/tracker'
New-Item -ItemType Directory -Force $logs | Out-Null
$source = New-FixtureFile $repoRoot 'input.cpp' 'source'
$outputs = @('a.obj', 'b.pch', 'c.res') | ForEach-Object { Join-Path $release "obj/$_" }
foreach ($output in $outputs) { Set-Content -LiteralPath $output 'compiled' }
foreach ($name in @('mom.node', 'sycl.dll')) { Set-Content -LiteralPath (Join-Path $release $name) 'linked' }
$read = Join-Path $logs 'CL.read.1.tlog'
$write = Join-Path $logs 'CL.write.1.tlog'
Set-Content -LiteralPath $read -Value @(('^' + $source), $source) -Encoding Unicode
$trackedStatePath = Join-Path $repoRoot 'outputs.json'
$currentSources = @(@{ Path = $source; Hash = Get-MomBuildHash $source })
function Admit-Fixture([bool]$Expected, $Writes) {
  if ($Writes) { Set-Content -LiteralPath $write -Value $Writes -Encoding Unicode }
  Set-Content -LiteralPath $trackedStatePath 'old receipt'
  $rejected = $false
  try { ${block} } catch { $rejected = $true }
  Assert-Fixture ($rejected -ne $Expected) 'unexpected tracker admission verdict'
  Assert-Fixture ((Test-Path -LiteralPath $trackedStatePath) -eq $Expected) 'invalid tracker receipt retained or published'
}
# Positive control includes every object/precompiled header/resource output.
$complete = @('^' + $source) + $outputs
Admit-Fixture $true $complete
Assert-Fixture (@((Read-MomBuildState $trackedStatePath).Outputs).Count -eq 5) 'complete graph receipt missing outputs'
$rows = @(Get-MomTrackedOutputs $build)
foreach ($row in $rows) { foreach ($inputRow in $row.Inputs) {
  Assert-Fixture ($inputRow.Path -is [string]) 'dependency path is not a string'
  Assert-Fixture (@($inputRow.Path.PSObject.Properties | Where-Object { $_.MemberType -eq 'NoteProperty' }).Count -eq 0) 'dependency path retained provider metadata'
} }
$json = @{ Outputs = $rows } | ConvertTo-Json -Depth 12 -Compress
Assert-Fixture ($json.Length -lt 10000) 'tiny tracker receipt expanded unexpectedly'
$parsed = $json | ConvertFrom-Json
Assert-Fixture (@($parsed.Outputs).Count -eq 3) 'serialized tracker outputs changed'
foreach ($row in $parsed.Outputs) { foreach ($inputRow in $row.Inputs) {
  Assert-Fixture ($inputRow.Path -is [string] -and $inputRow.Hash -match '^[A-F0-9]{64}$') 'serialized dependency schema changed'
} }
# Each generated extension is required, not only .obj; unmatched composite roots fail closed too.
foreach ($missing in $outputs) {
  Admit-Fixture $false @($complete | Where-Object { $_ -ne $missing })
}
Admit-Fixture $false (@('^' + $source + '|' + $source) + $outputs)
$emptyInputs = @($outputs | ForEach-Object { @{ Path = $_; Inputs = @() } })
Assert-Rejected { Assert-MomTrackedOutputCoverage $emptyInputs $build } 'empty tracked inputs admitted'
$outside = Join-Path $repoRoot 'outside'
New-Item -ItemType Directory $outside | Out-Null
$sentinel = New-FixtureFile $outside 'sentinel.obj' 'outside sentinel'
$sentinelHash = Get-MomBuildHash $sentinel
$junction = Join-Path $release 'junction'
& cmd.exe /d /c ('mklink /J "{0}" "{1}"' -f $junction, $outside) | Out-Null
Assert-Fixture ($global:LASTEXITCODE -eq 0) 'junction fixture failed'
Admit-Fixture $false $complete
Assert-Fixture ((Get-MomBuildHash $sentinel) -eq $sentinelHash) 'outside sentinel changed'
[IO.Directory]::Delete($junction)
Admit-Fixture $true
foreach ($output in $outputs) { Remove-Item -LiteralPath $output }
Remove-Item -LiteralPath $read, $write
Admit-Fixture $false
`, "TRACKER_COVERAGE_FIXTURE_OK", { strict: true });
  });

  for (const shadow of [ "0", "$null" ]) {
    for (const status of [ 0, 17, null ]) {
      windowsTest(`Windows incremental linker status ${status ?? "missing"} ignores local shadow ${shadow}`, root => {
        const rejected = status === 0 ? "$false" : "$true";
        const native = status === null ? "# No native status was produced."
          : `& powershell.exe -NoProfile -NonInteractive -Command 'exit ${status}'`;
        runBuild(root, String.raw`
$object = New-FixtureFile $fixture 'source.obj' 'object'
$output = Join-Path $fixture 'worker.dll'
$state = "$output.json"
function Invoke-FixtureLink {
  Set-Content -LiteralPath $output 'linked'
  ${native}
}
function Invoke-ScopedLink {
  $LASTEXITCODE = ${shadow}
  $rejected = $false
  try { Invoke-MomIncrementalLink 'Invoke-FixtureLink' @() @($object) $output $state 'context' } catch { $rejected = $true }
  if ($rejected -ne ${rejected}) { throw 'incorrect link status admission' }
  if ((Test-Path -LiteralPath $state) -ne (-not ${rejected})) { throw 'incorrect link receipt publication' }
  # Negative control: the old unqualified boundary reads this local shadow.
  $global:LASTEXITCODE = $null
  Invoke-FixtureLink
  if ($LASTEXITCODE -ne ${shadow}) { throw 'negative control lost local shadow' }
  if ($global:LASTEXITCODE -ne ${status ?? "$null"}) { throw 'native fixture status mismatch' }
}
Invoke-ScopedLink
`, "LINK_STATUS_FIXTURE_OK", { strict: true });
      });
    }
  }

  test("fingerprint keys are identical across fresh PowerShell processes", { skip: !windows },
    () => {
      function key(expression) {
        const command = `. ${psQuote(helper)}; Get-MomBuildKey (${expression})`;
        const digest = psCommand(command).trim();
        assert.match(digest, /^[A-F0-9]{64}$/);
        return digest;
      }
      assert.equal(key("@{ b=@(@{ y=2; x=1 }); a='value' }"), key("@{ a='value'; b=@(@{ x=1; y=2 }) }"));
    });

  test("Windows SYCL workers keep per-variant objects and use compiler dependencies", () => {
    const source = fs.readFileSync(helper, "utf8");
    assertMatches(source, [ /'-MD', '-MF', \$dep, '-MT', 'mom'/, /Get-MomBuildHash \$_\.Path/, /MOM_FORCE_REBUILD/ ]);
    for (const name of buildWorkers) {
      const worker = readScript(name);
      assertMatches(worker, [ /build\\\.incremental\\sycl-/, /Invoke-MomIncrementalLink/, /Complete-MomCompileTask/ ]);
      assertBefore(worker, "Invoke-MomIncrementalLink", "Remove-MomObsoleteCompileOutputs");
      assert.doesNotMatch(worker, /Remove-Item \$obj -Recurse|Remove-Item -Recurse -Force \$obj/);
    }
  });

  test("DPC++ workers isolate headers from inherited oneAPI compiler overrides", () => {
    const source = readScript("build-sycl-cuda-win.ps1");
    assert.match(source, /Remove-Item Env:CPATH, Env:CPLUS_INCLUDE_PATH, Env:C_INCLUDE_PATH/);
    assertBefore(source, "Remove-Item Env:CPATH", "Initialize-MomIncrementalBuild $obj");
    assert.match(source, /\$syclIncludes = .*Join-Path \$ToolchainDir 'include\\sycl'.*Join-Path \$ToolchainDir 'include'/);
    assert.match(source, /"-fno-strict-aliasing",\$inc\) \+ \$syclIncludes/);
  });

  test("DPC++ header isolation removes poisoned search paths in Windows PowerShell", { skip: !windows }, () => {
    const source = readScript("build-sycl-cuda-win.ps1"),
      cleanup = source.match(/^Remove-Item Env:CPATH[^\r\n]+/m)?.[0],
      includes = source.match(/^\$syclIncludes = [^\r\n]+/m)?.[0];
    assert(cleanup && includes);
    const command = `$ErrorActionPreference='Stop'; $ToolchainDir='C:\\selected-dpcpp';
      $env:CPATH='C:\\wrong-oneapi'; $env:CPLUS_INCLUDE_PATH=$env:CPATH; $env:C_INCLUDE_PATH=$env:CPATH;
      ${cleanup}
      ${includes}
      if ($env:CPATH -or $env:CPLUS_INCLUDE_PATH -or $env:C_INCLUDE_PATH) { throw 'Inherited header path survived' }
      if ($syclIncludes.Count -ne 2 -or $syclIncludes[0] -ne '-IC:\\selected-dpcpp\\include\\sycl' -or
          $syclIncludes[1] -ne '-IC:\\selected-dpcpp\\include') { throw 'Wrong selected header paths' }`;
    psCommand(command);
  });

  test("Windows publication guards precede output mutations", () => {
    const setup = extractBlock(helper, "function Initialize-MomSyclOutput", "function Get-MomBuildHash");
    assertRows([ "$out", "$publishedOutput" ], (leaf) =>
      assertBefore(setup, `Assert-MomBuildArtifactPath ${leaf} $buildRoot`,
        "New-Item -ItemType Directory", "Remove-Item -LiteralPath $publishedOutput"));
    assertRows(buildWorkers, (name) =>
      assertBefore(readScript(name), "Initialize-MomSyclOutput $obj $OutDir", "Initialize-MomIncrementalBuild $obj"));
    const source = readScript("build-windows-multicompiler.ps1");
    assertRows([ "$dest", "$out" ], (leaf) =>
      assertBefore(source, `Assert-MomBuildOutputTree ${leaf} $platformRoot`, `Remove-Item -LiteralPath ${leaf}`));
  });

  windowsTest("Windows publication rejects junction escapes without changing external sentinels", fixture => {
    const block = (name, start, end) => extractBlock(scriptPath(name), start, end);
    const blocks = [
      block("build-sycl-cuda-win.ps1", "$variant = if", "$buildContext = Initialize-"),
      block("build-sycl-adaptivecpp-win.ps1", "$obj = ", "$python = "),
    ];
    const save = block("build-windows-multicompiler.ps1", "function Save-Compiler(", "function Save-DpcppRuntime(");
    const reset = block("build-windows-multicompiler.ps1", "$out = Join-Path $repo 'build\\compilers'", "  # node-gyp requires");
    runBuild(fixture, String.raw`
function Resolve-RepoPath([string]$Path) { Resolve-MomBuildPath $Path }
${save}
$blocks = @(${blocks.map(psQuote).join(",")})
$index = 0
foreach ($block in $blocks) {
  $kinds = @('ordinary','published-junction','cache-junction')
  if ($block.Contains('sycl-acpp-')) { $kinds += 'relative-repo' }
  foreach ($kind in $kinds) {
    $index++
    $RepoRoot = Join-Path $fixture "worker-$index"
    New-Item -ItemType Directory -Force (Join-Path $RepoRoot 'build') | Out-Null
    Set-Location $RepoRoot
    $outside = Join-Path $fixture "outside-worker-$index"
    New-Item -ItemType Directory $outside | Out-Null
    Set-Content (Join-Path $outside 'sycl.dll') 'external worker sentinel'
    $OutDir = 'build/Release'; $Backend = 'hip'; $PortableOpencl = $false; $withCuda = $false
    if ($kind -eq 'relative-repo') { $RepoRoot = '.' }
    if ($kind -eq 'published-junction') {
      New-Item -ItemType Junction -Path 'build/Release' -Value $outside | Out-Null
    } elseif ($kind -eq 'cache-junction') {
      New-Item -ItemType Junction -Path 'build/.incremental' -Value $outside | Out-Null
    }
    $rejected = $false
    try { & ([scriptblock]::Create($block)) } catch { $rejected = $true }
    Assert-Fixture ($rejected -eq ($kind -notin @('ordinary','relative-repo'))) 'worker publication admission changed'
    Assert-Fixture ((Get-Content (Join-Path $outside 'sycl.dll')) -eq 'external worker sentinel') 'external DLL mutated'
    Assert-Fixture (@(Get-ChildItem $outside -Force).Count -eq 1) 'worker created external output directories'
    if ($kind -in @('ordinary','relative-repo')) { Assert-Fixture (Test-Path 'build/Release') 'ordinary output directory missing' }
  }
}
foreach ($kind in @('ordinary','ancestor-junction','destination-junction','nested-junction','root-nested-junction','root-ordinary')) {
  $repo = Join-Path $fixture $kind
  $platformRoot = Join-Path $repo 'build'
  $out = Join-Path $platformRoot 'compilers'
  $dest = Join-Path $out 'oneapi'
  New-Item -ItemType Directory -Force (Join-Path $platformRoot 'Release') | Out-Null
  Set-Location $repo
  Set-Content 'build/Release/mom.node' 'new node'
  Set-Content 'build/Release/sycl.dll' 'new DLL'
  $outside = Join-Path $fixture "outside-$kind"
  New-Item -ItemType Directory -Force (Join-Path $outside 'oneapi') | Out-Null
  Set-Content (Join-Path $outside 'oneapi/mom.node') 'external compiler sentinel'
  if ($kind -eq 'ancestor-junction') {
    New-Item -ItemType Junction -Path $out -Value $outside | Out-Null
  } else {
    New-Item -ItemType Directory -Force $out | Out-Null
    if ($kind -eq 'destination-junction') {
      New-Item -ItemType Junction -Path $dest -Value (Join-Path $outside 'oneapi') | Out-Null
    } else {
      New-Item -ItemType Directory $dest | Out-Null
      Set-Content (Join-Path $dest 'old.node') 'old local output'
      if ($kind -in @('nested-junction','root-nested-junction')) {
        New-Item -ItemType Junction -Path (Join-Path $dest 'nested') -Value $outside | Out-Null
      }
    }
  }
  $rejected = $false; $Compiler = 'all'; $Backend = 'all'; $Scope = 'all'
  try {
    if ($kind -like 'root-*') { & ([scriptblock]::Create(${psQuote(reset)})) }
    else { Save-Compiler oneapi }
  } catch { $rejected = $true }
  Assert-Fixture ($rejected -eq ($kind -notin @('ordinary','root-ordinary'))) 'compiler publication admission changed'
  Assert-Fixture ((Get-Content (Join-Path $outside 'oneapi/mom.node')) -eq 'external compiler sentinel') 'external compiler output mutated'
  Assert-Fixture (@(Get-ChildItem (Join-Path $outside 'oneapi') -Force).Count -eq 1) 'compiler copied external output'
  if ($rejected -and $kind -in @('nested-junction','root-nested-junction')) {
    Assert-Fixture ((Get-Content (Join-Path $dest 'old.node')) -eq 'old local output') 'recursive deletion began before validation'
  }
  if ($kind -eq 'ordinary') { Assert-Fixture ((Get-Content (Join-Path $dest 'mom.node')) -eq 'new node') 'ordinary publication failed' }
  if ($kind -eq 'root-ordinary') { Assert-Fixture (-not (Test-Path $out)) 'ordinary root reset failed' }
}
`, "PUBLICATION_FIXTURE_OK");
  });

  windowsTest("Windows retention prunes only obsolete current-variant outputs and abandoned receipts", fixture => {
    runBuild(fixture, String.raw`
Set-Location $fixture
$cache = Join-Path $fixture 'build/.incremental/sycl-dpcpp-cuda'
$other = Join-Path $fixture 'build/.incremental/sycl-dpcpp-portable'
New-Item -ItemType Directory -Force $cache, $other, (Join-Path $cache 'nested') | Out-Null
$current = Join-Path $cache 'current.obj'
$keep = @('current.obj','current.obj.d','current.obj.json','current.obj.spir64.d',
    'sycl.dll','sycl.lib','sycl.exp','link.json','notes.txt','notes.tmp','unrelated.d')
$prune = @('obsolete.obj','obsolete.obj.d','obsolete.obj.json','obsolete.obj.spir64.d',
    'obsolete.obj.nvptx64-nvidia-cuda.d')
foreach ($name in ($keep + $prune)) {
  Set-Content (Join-Path $cache $name) $name
}
Set-Content (Join-Path $other 'obsolete.obj') 'other variant'
Set-Content (Join-Path $cache 'nested/obsolete.obj') 'unowned nested output'
$suffix = '0123456789abcdef0123456789abcdef.tmp'
$temp = New-FixtureFile $cache "obsolete.obj.json.$suffix" 'abandoned receipt'
$otherTemp = New-FixtureFile $cache "user.json.$suffix" 'unowned temporary'
Remove-MomAbandonedBuildReceipts $cache
Assert-Fixture (-not (Test-Path -LiteralPath $temp)) 'abandoned receipt retained'
Assert-Fixture (Test-Path -LiteralPath (Join-Path $cache 'obsolete.obj')) 'admission removed compile progress'
Remove-MomObsoleteCompileOutputs $cache @($current)
foreach ($name in $prune) {
  Assert-Fixture (-not (Test-Path -LiteralPath (Join-Path $cache $name))) 'obsolete compile output retained'
}
foreach ($name in ($keep + 'nested/obsolete.obj')) {
  Assert-Fixture (Test-Path -LiteralPath (Join-Path $cache $name)) 'current or unowned output removed'
}
Assert-Fixture (Test-Path -LiteralPath $otherTemp) 'unowned receipt-like temporary removed'
Assert-Fixture ((Get-Content (Join-Path $other 'obsolete.obj')) -eq 'other variant') 'other variant removed'
$outside = Join-Path $fixture 'outside'
New-Item -ItemType Directory -Force $outside | Out-Null
Set-Content (Join-Path $outside 'obsolete.obj') 'outside'
$junction = Join-Path $fixture 'build/.incremental/redirected'
New-Item -ItemType Junction -Path $junction -Value $outside | Out-Null
Assert-Rejected { Remove-MomObsoleteCompileOutputs $junction @() } 'junction cache admitted'
Assert-Fixture ((Get-Content (Join-Path $outside 'obsolete.obj')) -eq 'outside') 'outside cache output removed'
`, "RETENTION_FIXTURE_OK");
  });

  windowsTest("PowerShell incremental receipts reject changed inputs, corruption and interrupted builds", fixture => {
    const initialize = `Initialize-MomIncrementalBuild $cache @(${psQuote(helper)}) @($sdk)`;
    const link = (args, context) =>
      `Invoke-MomIncrementalLink 'Invoke-FixtureLink' @(${args}) @($object) $output "$output.json" ${context}`;
    const linkObject = flag => link(`${psQuote(flag)}, $object, '-o', $output`, "'context'");
    runBuild(fixture, String.raw`
Set-Location $fixture
[Environment]::CurrentDirectory = [IO.Path]::GetTempPath()
$source = New-FixtureFile $fixture 'source with spaces.cpp' 'source'
$header = New-FixtureFile $fixture 'included.inc' 'header'
$deviceHeader = New-FixtureFile $fixture 'device only.inc' 'device-only header'
$object = Join-Path $fixture 'source.obj'
$output = Join-Path $fixture 'sycl.dll'
$resolvedSource = Resolve-MomBuildPath 'source with spaces.cpp'
Assert-Fixture ($resolvedSource -eq $source) "relative path used native cwd: expected=$source actual=$resolvedSource provider=$((Get-Location).ProviderPath) native=$([Environment]::CurrentDirectory)"
$script:compiles = 0
$script:links = 0
$script:fail = $false
$script:mutateLibrary = $false
$script:mutateAuxiliary = $false
function Invoke-FixtureCompiler {
  $script:compiles++
  $argList = @($args)
  if (@($argList | Where-Object { $_ -isnot [string] }).Count -ne 0) { throw 'Fixture compiler requires scalar string arguments' }
  $depIndex = [Array]::IndexOf($argList, '-MF') + 1
  $objIndex = [Array]::IndexOf($argList, '-o') + 1
  if ($depIndex -lt 1 -or $depIndex -ge $argList.Count -or $objIndex -lt 1 -or $objIndex -ge $argList.Count) {
    throw 'Fixture compiler requires explicit dependency and object arguments'
  }
  $dep = $argList[$depIndex]
  $obj = $argList[$objIndex]
  if ($script:fail) { Set-Content $obj 'partial'; $global:LASTEXITCODE = 1; return }
  Set-Content $obj "object $script:compiles"
  $slash = [string][char]92
  $escaped, $escapedHeader, $escapedDevice = @($source, $header, $deviceHeader) | ForEach-Object {
    $_.Replace($slash, $slash + $slash).Replace(' ', $slash + ' ')
  }
  Set-Content $dep ("mom: $escaped $escapedHeader" + [Environment]::NewLine + "mom: $escaped") -Encoding UTF8
  foreach ($deviceDep in @($argList | Where-Object { $_ -like '-MF?*' })) {
    Set-Content -LiteralPath $deviceDep.Substring(3) -Value "mom: $escaped $escapedDevice" -Encoding UTF8
  }
  $global:LASTEXITCODE = 0
}
function Invoke-FixtureLink {
  $script:links++
  Set-Content $output "linked $script:links"
  if ($script:mutateLibrary) { Set-Content $selectedLib 'library three' }
  if ($script:mutateAuxiliary) { Set-Content $auxiliary 'helper three' }
  $global:LASTEXITCODE = 0
  if ($script:fail) { $global:LASTEXITCODE = 1 }
}
function Compile-Fixture([string]$Context = 'context', [string]$Flag = '-O3') {
  # Each call models a fresh production build invocation.
  $script:MomBuildSnapshot = @()
  $task = New-MomCompileTask 'Invoke-FixtureCompiler' @($Flag, '-c', $source, '-o', $object) $source $object 'fixture' $Context
  if (-not $task.Skip) {
    # Named-variable splatting preserves scalar argv for a PowerShell function mock.
    $sourceBeforeCompile = Get-MomBuildHash $task.Source
    $compilerArgs = $task.Args
    & $task.Exe @compilerArgs
    if ($LASTEXITCODE -ne 0) { return $false }
    Assert-Fixture ((Get-MomBuildHash $task.Source) -eq $sourceBeforeCompile) 'fixture compiler changed source'
    try { Complete-MomCompileTask $task } catch {
      $completionFailure = $_
      try {
        $sourceRows = @($task.Before | Where-Object { $_.Path -eq $task.Source })
        $hashEqual = $sourceRows.Count -eq 1 -and $sourceRows[0].Hash -eq (Get-MomBuildHash $task.Source)
        Write-Host "COMPILE_FIXTURE_FAILURE ORDINAL=$script:compiles BEFORE_SOURCE_COUNT=$($sourceRows.Count) BEFORE_SOURCE_HASH_EQUAL=$([int]$hashEqual)"
      } catch { Write-Host "COMPILE_FIXTURE_FAILURE ORDINAL=$script:compiles DIAGNOSTIC_AVAILABLE=0" }
      throw $completionFailure
    }
  }
  return $true
}
Assert-Fixture (Compile-Fixture) 'first compile'
function Reject-ExternalEdit {
  Set-Content $header 'external edit after task admission'
  Assert-Rejected { ${linkObject("-shared")} } 'external dependency edit after admission accepted'
  Assert-Fixture (-not (Test-Path "$output.json")) 'external edit published receipt'
  Set-Content $header 'header'
}
Reject-ExternalEdit
Assert-Fixture (Compile-Fixture) 'unchanged compile'
Reject-ExternalEdit
Assert-Fixture ($script:compiles -eq 1) 'unchanged object not skipped'
$snapshotBefore = @($script:MomBuildSnapshot)
$script:MomBuildSnapshot += @{ Path = $header; Hash = ('0' * 64) }
Assert-Rejected { Assert-MomBuildInputs } 'contradictory dependency admissions were discarded'
$script:MomBuildSnapshot = $snapshotBefore
${linkObject("-shared")}
${linkObject("-shared")}
Assert-Fixture ($script:links -eq 1) 'unchanged link not skipped'
# Simulate edits that cannot be detected by a timestamp-only cache.
function Edit-FixtureFile($Path, $Content, [switch]$Append, [switch]$Backdate) {
  $time = (Get-Item $Path).LastWriteTimeUtc
  $length = (Get-Item $Path).Length
  if ($Append) { Add-Content $Path $Content } else { Set-Content $Path $Content }
  if ($Backdate) {
    $time = $time.AddDays(-1)
    Assert-Fixture ((Get-Item $Path).Length -eq $length) "backdated fixture changed size: $Path"
  }
  (Get-Item $Path).LastWriteTimeUtc = $time
}
Edit-FixtureFile $header 'changed header'
Assert-Fixture (Compile-Fixture) 'header rebuild'
Assert-Fixture ($script:compiles -eq 2) 'transitive inc change not rebuilt'
${linkObject("-shared")}
Assert-Fixture ($script:links -eq 2) 'object change not relinked'
Set-Content $output 'corrupt DLL'
${linkObject("-shared")}
Assert-Fixture ($script:links -eq 3) 'corrupt DLL admitted'
$script:fail = $true
Assert-Rejected { ${linkObject("-changed")} } 'failed link accepted'
Assert-Fixture (-not (Test-Path "$output.json")) 'failed link receipt retained'
$script:fail = $false
${linkObject("-changed")}
Assert-Fixture ($script:links -eq 5) 'failed link not retried'
Set-Content $object 'corrupt'
Assert-Fixture (Compile-Fixture) 'corrupt object rebuild'
Assert-Fixture ($script:compiles -eq 3) 'corrupt object admitted'
Assert-Fixture (Compile-Fixture 'changed toolchain') 'toolchain rebuild'
Assert-Fixture (Compile-Fixture 'changed toolchain' '-O2') 'command rebuild'
Assert-Fixture ($script:compiles -eq 5) 'command context not invalidated'
$script:fail = $true
Set-Content $header 'failure trigger'
Assert-Fixture (-not (Compile-Fixture)) 'failed compile accepted'
Assert-Fixture (-not (Test-Path "$object.json")) 'failure receipt retained'
$script:fail = $false
Assert-Fixture (Compile-Fixture) 'failed compile retry'
Assert-Fixture ($script:compiles -eq 7) 'partial output admitted'
$env:MOM_FORCE_REBUILD = '1'
Assert-Fixture (Compile-Fixture) 'forced compile'
Assert-Fixture ($script:compiles -eq 8) 'force ignored'
$env:MOM_FORCE_REBUILD = ''
$task = New-MomCompileTask 'Invoke-FixtureCompiler' @('-O3', '-c', $source, '-o', $object) $source $object 'fixture' 'midbuild'
$sourceBeforeCompile = Get-MomBuildHash $task.Source
$compilerArgs = $task.Args
& $task.Exe @compilerArgs
Assert-Fixture ((Get-MomBuildHash $task.Source) -eq $sourceBeforeCompile) 'fixture compiler changed source before deliberate mutation'
Edit-FixtureFile $source 'changed while compiling'
Assert-Rejected { Complete-MomCompileTask $task } 'midbuild source change admitted'
Assert-Fixture (-not (Test-Path "$object.json")) 'midbuild failure receipt published'
foreach ($targets in @('spir64', 'spir64,nvidia_gpu_sm_80', 'nvptx64-nvidia-cuda')) {
  $flags = @('-fsycl', "-fsycl-targets=$targets", '-c', $source, '-o', $object)
  $task = New-MomCompileTask 'Invoke-FixtureCompiler' $flags $source $object 'device fixture' 'device graph'
  Assert-Fixture ($task.DepFiles.Count -eq (1 + ($targets -split ',').Count)) 'wrong number of frontend dependency files'
  Assert-Fixture (('-Xsycl-target-frontend=spir64' -in $task.Args) -eq $targets.Contains('spir64')) 'wrong SPIR frontend dependency flag'
  Assert-Fixture (('-Xsycl-target-frontend=nvptx64-nvidia-cuda' -in $task.Args) -eq ($targets -ne 'spir64')) 'wrong CUDA frontend dependency flag'
  $compilerArgs = $task.Args
  & $task.Exe @compilerArgs
  Complete-MomCompileTask $task
  $state = Read-MomBuildState $task.State
  Assert-Fixture (@($state.Dependencies | Where-Object { $_.Path -eq $deviceHeader }).Count -eq 1) 'device-only dependencies missing or duplicated'
  $warm = New-MomCompileTask 'Invoke-FixtureCompiler' $flags $source $object 'device fixture' 'device graph'
  Assert-Fixture $warm.Skip 'unchanged complete device graph not skipped'
  Edit-FixtureFile $deviceHeader 'backdated device edit' -Append
  $task = New-MomCompileTask 'Invoke-FixtureCompiler' $flags $source $object 'device fixture' 'device graph'
  Assert-Fixture (-not $task.Skip) 'backdated device-only header was ignored'
  Assert-Fixture (@($task.DepFiles | Where-Object { Test-Path -LiteralPath $_ }).Count -eq 0) 'stale frontend dependency files retained'
  $compilerArgs = $task.Args
  foreach ($fault in @('missing','malformed')) {
    & $task.Exe @compilerArgs
    if ($fault -eq 'missing') { Remove-Item -LiteralPath $task.DepFiles[-1] }
    else { Set-Content -LiteralPath $task.DepFiles[-1] -Value 'unexpected: source.cpp' }
    Assert-Rejected { Complete-MomCompileTask $task } "$fault device graph admitted"
    Assert-Fixture (-not (Test-Path $task.State)) "$fault device graph published state"
  }
  & $task.Exe @compilerArgs
  Complete-MomCompileTask $task
}
$sdk = Join-Path $fixture 'sdk'
$cache = Join-Path $fixture 'build/.incremental/fixture'
New-Item -ItemType Directory -Force (Join-Path $sdk 'include'), (Join-Path $sdk 'nvvm/libdevice') | Out-Null
$libdevice = New-FixtureFile $sdk 'nvvm/libdevice/libdevice.10.bc' 'bitcode version one'
$env:PATH = 'fixture;other'
$env:LIB = ''
$context = ${initialize}
$env:PATH = 'fixture;fixture;other'
Assert-Fixture ((${initialize}) -eq $context) 'duplicate PATH caused miss'
Set-Content (Join-Path $sdk 'include/new.h') 'new header'
$next = ${initialize}
Assert-Fixture ($next -ne $context) 'include membership change admitted'
Edit-FixtureFile $libdevice 'bitcode version two'
Assert-Fixture ((${initialize}) -ne $next) 'restored-timestamp libdevice change admitted'
New-Item -ItemType Directory (Join-Path $sdk 'bin') | Out-Null
foreach ($name in @('include\cuda.h', 'bin\ptxas.exe', 'bin\nvlink.exe', 'bin\fatbinary.exe', 'bin\llvm-objcopy.exe',
    'bin\sycl-post-link.exe', 'bin\llvm-spirv.exe', 'bin\clang-offload-wrapper.exe', 'bin\clang-offload-bundler.exe')) {
  $auxiliary = New-FixtureFile $sdk $name 'helper one'
  $context = ${initialize}
  Assert-Fixture (@($script:MomBuildSnapshot | Where-Object { $_.Path -eq $auxiliary }).Count -eq 1) 'auxiliary missing or duplicated in snapshot'
  Edit-FixtureFile $auxiliary 'helper two' -Backdate
  Assert-Fixture ((${initialize}) -ne $context) 'same-size backdated auxiliary change admitted'
}
$context = ${initialize}
$script:mutateAuxiliary = $true
Assert-Rejected { ${link("'-auxiliary-change'", "$context")} } 'auxiliary changed during link admitted'
Assert-Fixture (-not (Test-Path "$output.json")) 'changed-auxiliary link receipt published'
$script:mutateAuxiliary = $false
$libDir = Join-Path $fixture 'selected-libs'
New-Item -ItemType Directory $libDir | Out-Null
$selectedLib = New-FixtureFile $libDir 'selected.lib' 'library one'
$env:LIB = $libDir
$context = ${initialize}
$env:LIB = "$libDir;$libDir"
Assert-Fixture ((${initialize}) -eq $context) 'duplicate LIB directory caused miss'
Edit-FixtureFile $selectedLib 'library two' -Backdate
$next = ${initialize}
Assert-Fixture ($next -ne $context) 'same-size backdated selected library change admitted'
$script:mutateLibrary = $true
Assert-Rejected { ${link("'-library-change'", "$next")} } 'library changed during link admitted'
Assert-Fixture (-not (Test-Path "$output.json")) 'changed-library link receipt published'
$script:mutateLibrary = $false
$context = ${initialize}
$libraryCountBefore = @($script:MomBuildSnapshot | Where-Object { $_.Path -eq $selectedLib }).Count
Assert-Fixture ($libraryCountBefore -eq 1) 'selected library missing or duplicated in snapshot'
$newLib = New-FixtureFile $libDir 'new.lib' 'new candidate'
Assert-Rejected { Assert-MomBuildInputs } 'library membership changed during build admitted'
$next = ${initialize}
$libraryCountAfter = @($script:MomBuildSnapshot | Where-Object { $_.Path -in @($selectedLib, $newLib) }).Count
Write-Host "SDK_FIXTURE LIBRARY_INPUTS_BEFORE=$libraryCountBefore LIBRARY_INPUTS_AFTER=$libraryCountAfter LIBRARY_KEY_CHANGED=$([int]($next -ne $context))"
Assert-Fixture ($libraryCountAfter -eq 2) 'new library candidate missing or duplicated in snapshot'
Assert-Fixture ($next -ne $context) 'new library candidate reused key'
`, "INCREMENTAL_FIXTURE_OK", { strict: true, cwd: os.tmpdir() });
  });
});

test.describe("Windows command handling", { concurrency: false }, () => {
  test("Windows command builder quotes safe arguments and rejects unsafe expansion", () => {
    assert.equal(windowsCommand.quoteWindowsCmdArg("C:\\Program Files\\mom.cmd"), '"C:\\Program Files\\mom.cmd"');
    assert.equal(windowsCommand.quoteWindowsCmdArg("C:\\Program Files\\mom\\"), '"C:\\Program Files\\mom\\\\"');
    assert.equal(windowsCommand.buildWindowsCmd([
      "C:\\Program Files\\mom.cmd", "bench", "fake", "gpu1 & whoami",
    ]), '"C:\\Program Files\\mom.cmd" bench fake "gpu1 & whoami"');
    assert.deepEqual(windowsCommand.windowsCmdArgs([
      "C:\\Program Files\\mom.cmd", "bench",
    ]), [ "/d", "/v:off", "/s", "/c", '""C:\\Program Files\\mom.cmd" bench"' ]);
    for (const unsafe of [ "gpu%0", 'gpu"0', "gpu\n0" ]) {
      assert.throws(() => windowsCommand.buildWindowsCmd([ "mom.cmd", unsafe ]), /cannot safely preserve/);
    }
  });

  test("Windows command builder preserves arguments through cmd.exe", { skip: process.platform !== "win32" }, (t) => {
    const temp = plainTempDir(t, "mom-windows-command-");
    const capture = path.join(temp, "capture.js");
    const batch = path.join(temp, "capture args.cmd");
    const expected = [ "plain", "two words", "amp&ersand", "pipe|value", "paren(value)",
      "caret^value", "bang!value", "C:\\path with space\\", "" ];
    fs.writeFileSync(capture, '"use strict";\nprocess.stdout.write(JSON.stringify(process.argv.slice(2)));\n');
    fs.writeFileSync(batch,
      '@echo off\r\nsetlocal DisableDelayedExpansion\r\n"%MOM_TEST_NODE%" "%~dp0capture.js" %*\r\n');
    const result = spawnSync(process.env["ComSpec"] || "cmd.exe",
      windowsCommand.windowsCmdArgs([ batch, ...expected ]), {
        encoding: "utf8",
        env: { ...process.env, MOM_TEST_NODE: process.execPath },
        windowsHide: true,
        windowsVerbatimArguments: true,
        timeout: 30000,
      });
    assert.equal(result.status, 0, result.stderr || result.error?.message);
    assert.deepEqual(JSON.parse(result.stdout), expected);
  });
});
