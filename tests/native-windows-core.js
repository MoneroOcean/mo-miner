"use strict";

const { test, assert, fs, path, spawnSync, tempDir, repo, writeFile, writeJson, mkdir, writeFiles, assertThrowsEach,
  assertProperties, assertRows, writeArchive, os, describe, assertFields, readJson: readFixture, sha256,
  fixtureTest, readJson, testCases, plainTempDir, rewriteReadOnly, fixtureTests } = require("./common/host-test");
const { windowsCoreIncludeMembership, validateWindowsCoreDescriptor, intelCoreCompilerVersion,
  validatePortableEnvironment, sanitizeBuildEnvironment, windowsCorePlan, runTool, parseDumpbinSymbols,
  parseDumpbinArchive, inspectCoreProject, stageSourceTree, cleanupCoreSourceJunctions, buildNativeWindowsCore,
  windowsCoreCacheRoot, acquireWindowsCoreCacheLock, windowsCoreIncludeRoots, windowsCoreEnvironmentSha256,
  windowsCoreCacheDecision, windowsCoreCurrentCacheAdmission, clearWindowsCoreRelease, windowsCoreTrackerRowsScript,
  windowsCoreTrackerEnvironment, verifyWindowsCoreTrackerInputs } = require("../scripts/build-native-windows-core");
const { extractBlock, controllerSupport: supportFixture, workspaceFixture, toolsFixture, localBuildId: id, hostSdk,
  coordinator, traceStages, write, localBuildId, assertScopeFirst,
  windowsLlvmFixture } = require("./common/local-native-windows");
const { fileHash, readBuildJson, sha256Text } = require("../scripts/build-source-inputs");
const windowsLlvm_3 = require("../scripts/build-local-native-windows-sdk");

const binding = fs.readFileSync(path.join(repo, "binding.gyp"), "utf8");
const coreSource = fs.readFileSync(path.join(repo, "native/core.cpp"), "utf8");
const gpuHeader = fs.readFileSync(path.join(repo, "sycl/lib.h"), "utf8");
const fixtureNodeGypDir = "node-gyp";
const windowsSources = [
  "xmrig/crypto/common/VirtualMemory_win.cpp", "xmrig/backend/cpu/platform/BasicCpuInfo.cpp",
  "xmrig/hw/msr/Msr.cpp", "xmrig/hw/msr/Msr_win.cpp", "xmrig/crypto/rx/RxFix_win.cpp",
  "xmrig/crypto/randomx/jit_compiler_x86.cpp", "xmrig/crypto/randomx/jit_compiler_x86_static.asm",
  "xmrig/crypto/cn/asm/win64/cn_main_loop.asm",
];
const escapeRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function commandPath(command) {
  const result = spawnSync(process.platform === "win32" ? "where.exe" : "which", [ command ], { encoding: "utf8", timeout: 5000 });
  return result.status === 0 && !result.error ? result.stdout.trim().split(/\r?\n/)[0] : undefined;
}

function findGyp() {
  const nodeGyp = commandPath("node-gyp");
  const npmRoot = spawnSync("npm", [ "root", "-g" ], { encoding: "utf8", timeout: 5000 }).stdout?.trim();
  const candidates = [
    process.env["MOM_GYP"],
    nodeGyp && path.resolve(path.dirname(nodeGyp), "../gyp/gyp_main.py"),
    npmRoot && path.join(npmRoot, "node-gyp/gyp/gyp_main.py"),
    npmRoot && path.join(npmRoot, "npm/node_modules/node-gyp/gyp/gyp_main.py"),
    path.join(path.dirname(process.execPath), "node_modules/npm/node_modules/node-gyp/gyp/gyp_main.py"),
    "/usr/share/nodejs/node-gyp/gyp/gyp_main.py",
    "/usr/local/lib/node_modules/npm/node_modules/node-gyp/gyp/gyp_main.py",
  ];
  return candidates.find(c => c && fs.statSync(c, { throwIfNoEntry: false })?.isFile());
}

const gyp = findGyp();
const runnablePython = cmd => cmd && spawnSync(cmd, [ "--version" ], { encoding: "utf8", timeout: 5000 }).status === 0 ? cmd : undefined;
const python = process.env["PYTHON"] || runnablePython(commandPath("python3") && "python3") || runnablePython(commandPath("python"));
const gypRoot = gypFile => path.dirname(path.dirname(gypFile));

function commonGypFlags(osName, nativeCore, nodeGypDir) {
  return [
    "-Goutput_dir=.", `-DOS=${osName}`, "-Dtarget_arch=x64", `-Dmom_native_core=${nativeCore}`,
    "-Dmom_native_uv_include=/sdk/libuv/include", "-Dlibrary=shared_library", "-Dvisibility=default",
    "-Dnode_root_dir=/tmp/node", `-Dnode_gyp_dir=${nodeGypDir}`, `-Dmodule_root_dir=${repo}`,
    "-Dnode_engine=v8", "-Dnode_lib_file=/tmp/node/node.lib", "-Dstandalone_static_library=1",
    "-I", path.join(gypRoot(gyp), "addon.gypi"), `--depth=${repo}`,
  ];
}

function generate(t, nativeCore, osName = "win") {
  if (!gyp || !python) { t.skip("Python GYP is unavailable for disposable graph generation"); return undefined; }
  const output = tempDir(t, "mom-native-windows-core-gyp-");
  const args = [ gyp, path.join(repo, "binding.gyp"), "-f", "make", "--generator-output", output, ...commonGypFlags(osName, nativeCore, fixtureNodeGypDir) ];
  const result = spawnSync(python, args, { cwd: repo, encoding: "utf8", timeout: 30000, maxBuffer: 16 << 20 });
  assert.equal(result.status, 0, `GYP generation failed:\n${result.stdout}\n${result.stderr}`);
  return {
    mom: fs.readFileSync(path.join(output, "mom.target.mk"), "utf8"),
    core: fs.readFileSync(path.join(output, "mom_native_core.target.mk"), "utf8"),
    directory: output,
  };
}

function generateFakeMsvsProject(t, nodeDefaults = false, intel = false) {
  if (!gyp || !python) { t.skip("Python GYP is unavailable for configure-only MSVS project generation"); return undefined; }
  const sourceDir = tempDir(t, "mom-native-windows-core-msvs-"), output = path.join(sourceDir, "generated");
  writeFile(path.join(sourceDir, "binding.gyp"), binding);
  const common = path.join(sourceDir, "node-common.gypi");
  if (nodeDefaults) {
    const msvs_settings = {
      VCCLCompilerTool: { WholeProgramOptimization: "true", AdditionalOptions: [ "/Zc:__cplusplus", "-std:c++20", "/Zm2000" ]},
      VCLibrarianTool: { AdditionalOptions: [ "/LTCG:INCREMENTAL" ]},
      VCLinkerTool: { AdditionalOptions: [ "/LTCG:INCREMENTAL" ]},
    };
    writeJson(common, { target_defaults: {
      include_dirs: [ "<(node_root_dir)/deps/uv/include" ], defines: [ "_HAS_EXCEPTIONS=0" ],
      configurations: { Debug: { msvs_settings }, Release: { msvs_settings }},
    }});
  }
  const wrapper = `import os, sys
sys.path.insert(0, ${JSON.stringify(path.join(path.dirname(gyp), "pylib"))})
import gyp, gyp.easy_xml
from gyp import MSVSVersion
def write_xml(content, filename, encoding='utf-8', pretty=False, win32=False):
    if os.path.dirname(filename): os.makedirs(os.path.dirname(filename), exist_ok=True)
    xml = gyp.easy_xml.XmlToString(content, encoding, pretty)
    with open(filename, 'w', encoding=encoding, newline='') as s: s.write(xml.decode(encoding) if isinstance(xml, bytes) else xml)
gyp.easy_xml.WriteXmlIfChanged = write_xml
fake = MSVSVersion.VisualStudioVersion('2022', 'Fake Visual Studio 2022', '12.00', '17.0', False, True, ${JSON.stringify(path.join(sourceDir, "fake-vs"))}, False, default_toolset='v143', compatible_sdks=[])
MSVSVersion.SelectVisualStudioVersion = lambda version=None, e=None: fake
sys.argv = ['gyp_main.py'] + sys.argv[1:]
sys.exit(gyp.script_main())`;
  const args = [ "-c", wrapper, "binding.gyp", "-f", "msvs", "--generator-output", output, `-Dmom_native_intel=${Number(intel)}`,
    ...commonGypFlags("win", 1, gypRoot(gyp)), ...(nodeDefaults ? [ "-I", common ] : []) ];
  const result = spawnSync(python, args, { cwd: sourceDir, encoding: "utf8", timeout: 30000, maxBuffer: 16 << 20 });
  assert.equal(result.status, 0, `configure-only MSVS generation failed:\n${result.stdout}\n${result.stderr}`);
  return {
    project: fs.readFileSync(path.join(output, "mom_native_core.vcxproj"), "utf8"),
    addonProject: fs.readFileSync(path.join(output, "mom.vcxproj"), "utf8"),
  };
}

function objectGraph(makefile) {
  const body = makefile.match(/\r?\nOBJS := \\\r?\n([\s\S]*?)\r?\n\r?\n# Add/)?.[1];
  assert.ok(body);
  return new Set(body.split(/\r?\n/).map(line => line.trim().replace(/\\$/, "").trim())
    .filter(line => line.startsWith("$(obj).target/$(TARGET)/") && !line.includes("win_delay_load_hook.o")));
}

const semanticMakefile = mk => mk.replace(/\n\$\(obj\)\.\$\(TOOLSET\)\/\$\(TARGET\)\/%.o: [^\n]+\n\t@\$\(call do_cmd,[^\n]+\n/g, "\n");
const nativeTarget = () => extractBlock(path.join(repo, "binding.gyp"), '"target_name": "mom_native_core"', '\n    {\n      "target_name": "hoohash_host"', "native Core target block");

test.describe("Windows opt-in native Core GYP graph", () => {
  test("tracks include-tree file contents as well as membership", t => {
    const root = tempDir(t, "mom-native-windows-core-includes-"), header = writeFile(path.join(root, "sdk.h"), "alpha");
    const first = windowsCoreIncludeMembership([ root ]), same = windowsCoreIncludeMembership([ root ]);
    assert.ok(first.complete && same.complete && same.sha256 === first.sha256);
    writeFile(header, "omega");
    const changed = windowsCoreIncludeMembership([ root ]);
    assert.ok(changed.complete && changed.sha256 !== first.sha256);
    assert.deepEqual(changed.roots, first.roots);
  });

  test("preserves Engineering mom semantics while isolating the 57-object Windows Core static graph", t => {
    const baseline = generate(t, 0), native = generate(t, 1);
    if (!baseline || !native) { return; }
    assert.notEqual(baseline.directory, native.directory);
    assert.equal(semanticMakefile(native.mom), semanticMakefile(baseline.mom));
    assert.match(baseline.mom.replace(/\\/g, "/"), new RegExp(`${fixtureNodeGypDir}/src/win_delay_load_hook\\.o`));
    assert.doesNotMatch(baseline.mom.replace(/\\/g, "/"), /node_modules\/node-gyp\/src\/win_delay_load_hook\.o/);

    assert.doesNotMatch(baseline.core, /\$\(obj\)\.target\/mom_native_core\.a/);
    assert.match(native.core, /\$\(obj\)\.target\/mom_native_core\.a/);
    assert.match(native.core, /TARGET := mom_native_core/);

    const engineeringObjects = objectGraph(baseline.mom), nativeObjects = objectGraph(native.core);
    assert.deepEqual([ ...nativeObjects ].sort(), [ ...engineeringObjects ].sort());
    assert.equal(nativeObjects.size, 57);
    assert.ok([ ...nativeObjects ].some(o => o.includes("xmrig/crypto/randomx/aes_hash.o")));
    assert.ok([ ...nativeObjects ].some(o => o.includes("xmrig/3rdparty/argon2/lib/argon2.o")));

    for (const forbidden of [
      "win_delay_load_hook", "NODE_GYP_MODULE_NAME", "USING_UV_SHARED", "USING_V8_SHARED",
      "V8_DEPRECATION_WARNINGS", "BUILDING_NODE_EXTENSION", "HOST_BINARY", "node.lib", "/tmp/node/include/node",
      "/tmp/node/src", "/tmp/node/deps/openssl", "/tmp/node/deps/uv/include", "/tmp/node/deps/zlib", "/tmp/node/deps/v8/include",
    ]) { assert.doesNotMatch(native.core, new RegExp(escapeRe(forbidden)), forbidden); }
    assert.match(native.core, /-I\/sdk\/libuv\/include/);
    assert.match(baseline.mom, /sycl\.(?:so|dll)/);
    assert.doesNotMatch(native.core, /\$\(builddir\)\/sycl|sycl\.(?:so|dll)/i);

    for (const define of [ "MOM_NATIVE_RUNTIME", "NOMINMAX", "WIN32_LEAN_AND_MEAN", "_CRT_SECURE_NO_WARNINGS", "XMRIG_FEATURE_ASM" ]) {
      assert.match(native.core, new RegExp(`-D${escapeRe(define)}`));
    }
    assert.doesNotMatch(native.core, /MOM_SYCL_/);
  });

  test("pins binding.gyp inventory, static MSVC v143 C++20 policy, cleared addon defaults, and N-API guard", () => {
    const sourceInventory = binding.slice(binding.indexOf('"mom_core_sources"'), binding.indexOf('"mom_core_linux_sources"'));
    for (const source of [ ...windowsSources, "native/core.cpp", "xmrig/crypto/randomx/reciprocal.c", "xmrig/crypto/ghostrider/ghostrider.cpp" ]) {
      assert.equal((sourceInventory.match(new RegExp(`"${escapeRe(source)}"`, "g")) || []).length, 1, source);
    }
    const target = nativeTarget();
    for (const pattern of [
      /"type": "none"/, /OS=='win' and mom_native_core==1/, /"type": "static_library"/,
      /"sources": \[ "<@\(mom_core_sources\)", "<@\(mom_core_windows_sources\)" \]/,
      /"LanguageStandard": "stdcpp20"/, /"AdditionalOptions": \[ "\/O2", "\/fp:strict" \]/,
      /"include_dirs": \[ "<@\(mom_core_include_dirs\)", "<\(mom_native_uv_include\)" \]/, /"MOM_NATIVE_RUNTIME"/,
    ]) { assert.match(target, pattern); }
    assert.doesNotMatch(target, /"dependencies"/);
    assert.equal((target.match(/"msbuild_toolset": "v143"/g) || []).length, 2);
    assert.equal((target.match(/"RuntimeLibrary": 0/g) || []).length, 2);
    for (const prop of [ "defines!", "include_dirs!", "libraries!", "win_delay_load_hook" ]) {
      assert.match(target, new RegExp(`"${escapeRe(prop)}`));
    }
    for (const inc of [ ".", "xmrig", "xmrig/3rdparty/argon2/include", "xmrig/3rdparty/argon2/lib" ]) {
      assert.match(binding, new RegExp(`"${escapeRe(inc)}"`));
    }
    assert.match(coreSource, /#ifndef MOM_NATIVE_RUNTIME[\s\S]*#include ["<]node-worker\.h[">][\s\S]*#endif/);
  });

  test("uses direct GPU declarations only for native Windows, preserving the Engineering DLL ABI", t => {
    const compiler = [ process.env["CXX"], "clang++", "c++" ].find(name => name && commandPath(name));
    if (!compiler) { t.skip("C++ preprocessor unavailable"); return; }
    const visibility = gpuHeader.match(/^#if defined\(_WIN32\) && defined\(MOM_NATIVE_RUNTIME\)[\s\S]*?^#endif/m)?.[0];
    assert.ok(visibility);
    for (const [ defines, expected ] of [
      [[], "" ], [[ "_WIN32" ], "__declspec(dllimport)" ], [[ "_WIN32", "MOM_SYCL_BUILD" ], "__declspec(dllexport)" ],
      [[ "_WIN32", "MOM_NATIVE_RUNTIME" ], "" ], [[ "_WIN32", "MOM_NATIVE_RUNTIME", "MOM_SYCL_BUILD" ], "" ],
    ]) {
      const result = spawnSync(compiler, [ "-E", "-dM", "-x", "c++", "-U_WIN32", ...defines.map(d => "-D" + d), "-" ], {
        input: visibility, encoding: "utf8", timeout: process.platform === "win32" ? 30000 : 10000, maxBuffer: 1 << 20,
      });
      assert.equal(result.status, 0, result.error?.message || result.stderr);
      assert.equal(result.stdout.match(/^#define MOM_SYCL_API([^\n]*)/m)?.[1]?.trim(), expected);
    }
  });

  test("keeps Linux defaults on Unix CPU sources and rejects non-x86_64 architectures", { skip: process.platform !== "linux" }, t => {
    const arm = spawnSync("bash", [ path.join(repo, "scripts/cpu-feature.sh"), "defines", "arm64" ], { cwd: repo, encoding: "utf8" });
    assertProperties(arm, { status: 1, stdout: "" });
    assert.match(arm.stderr, /x86-64 only, not arm64/);

    const linux = generate(t, 0, "linux");
    if (!linux) { return; }
    const objects = [ ...objectGraph(linux.mom) ];
    for (const expected of [ "VirtualMemory_unix.o", "BasicCpuInfo.o", "jit_compiler_x86_static.o" ]) {
      assert.ok(objects.some(o => o.includes(expected)), expected);
    }
    for (const excluded of [ "VirtualMemory_win.o", "cn_main_loop.asm.o" ]) {
      assert.ok(objects.every(o => !o.includes(excluded)), excluded);
    }
    assert.match(linux.mom, /sycl\.a/);
  });

  test("emits standalone MSVS Core projects free of Node LTCG/exception defaults and supports Intel AES flags", t => {
    const plain = generateFakeMsvsProject(t), withNode = generateFakeMsvsProject(t, true), intel = generateFakeMsvsProject(t, true, true);
    if (!plain || !withNode || !intel) { return; }
    assert.match(plain.project, /<ConfigurationType>StaticLibrary<\/ConfigurationType>/);
    assert.equal((plain.project.match(/<PlatformToolset>v143<\/PlatformToolset>/g) || []).length, 1);
    assert.equal((plain.project.match(/<RuntimeLibrary>MultiThreaded<\/RuntimeLibrary>/g) || []).length, 2);
    assert.equal((plain.project.match(/<ExceptionHandling>Sync<\/ExceptionHandling>/g) || []).length, 2);
    assert.match(plain.project, /jit_compiler_x86_static\.asm[\s\S]*cn_main_loop\.asm|cn_main_loop\.asm[\s\S]*jit_compiler_x86_static\.asm/);
    assert.match(plain.project, /MOM_NATIVE_RUNTIME/);
    assert.doesNotMatch(plain.project, /<ProjectReference\b|sycl\.vcxproj|win_delay_load_hook|node\.lib|NODE_GYP_MODULE_NAME|HOST_BINARY/);

    assert.doesNotMatch(withNode.project, /_HAS_EXCEPTIONS=0|\/LTCG|<WholeProgramOptimization>true<\/WholeProgramOptimization>|node[\\/]deps[\\/]uv[\\/]include|-std:c\+\+20/i);
    assert.match(withNode.project, /sdk[\\/]libuv[\\/]include/);
    assert.match(withNode.project, /<ExceptionHandling>Sync<\/ExceptionHandling>/);
    assert.match(withNode.project, /<WholeProgramOptimization>false<\/WholeProgramOptimization>/);
    assert.match(withNode.project, /\/Zc:__cplusplus/);

    for (const flag of [
      "-maes", "-fgnuc-version=4.2.1", "-Wno-error=incompatible-pointer-types", "-Wno-error=incompatible-function-pointer-types",
      "-Wno-error=int-conversion", "-Wno-error=implicit-int", "-Wno-error=implicit-function-declaration",
    ]) {
      assert.ok(!withNode.project.includes(flag) && intel.project.includes(flag) && intel.addonProject.includes(flag), flag);
    }
    assert.match(intel.project, /<MultiProcessorCompilation>false<\/MultiProcessorCompilation>/);
    assert.doesNotMatch(intel.project, /\/arch:AVX|march=native|QxHost/);
  });
});

function fixture(t) {
  const directory = tempDir(t, "mom-windows-core-build-"), msvcRel = "MSVC/14.44.35207/bin/HostX64/x64";
  const written = writeFiles(directory, [
    "node-gyp.js", "MSBuild.exe", "python.exe",
    `${msvcRel}/dumpbin.exe`, `${msvcRel}/cl.exe`, `${msvcRel}/lib.exe`, `${msvcRel}/ml64.exe`,
    ...[ "uv.h", "uv/win.h", "uv/errno.h", "uv/tree.h", "uv/threadpool.h", "uv/version.h" ].map(h => [ `libuv/include/${h}`, "#pragma once\n" ]),
  ], "tool\n");
  const nodeGyp = written["node-gyp.js"], msbuild = written["MSBuild.exe"], python = written["python.exe"];
  const dumpbin = written[`${msvcRel}/dumpbin.exe`], cl = written[`${msvcRel}/cl.exe`];
  const lib = written[`${msvcRel}/lib.exe`], ml64 = written[`${msvcRel}/ml64.exe`];
  const libuvInclude = path.join(directory, "libuv/include"), output = path.join(directory, "output");
  const config = { version: 1, nodeGyp, msbuild, dumpbin, python, libuvInclude };
  const descriptor = writeJson(path.join(directory, "windows-core.json"), config);
  return { directory, config, descriptor, output, nodeGyp, msbuild, dumpbin, cl, lib, ml64, python, libuvInclude };
}

test.describe("Windows Core producer admission and plan", () => {
  test("admits only the explicit v1 descriptor and plans private configure/MSBuild argv outside repo", t => {
    const f = fixture(t);
    assert.deepEqual(validateWindowsCoreDescriptor(f.config), f.config);
    const { python: _python, ...withoutPython } = f.config;
    assertThrowsEach(invalid => validateWindowsCoreDescriptor(invalid), [
      withoutPython, { ...f.config, version: 2 }, { ...f.config, unknown: f.nodeGyp },
      { ...f.config, nodeGyp: path.join(f.directory, "node-gyp.cmd") }, { ...f.config, msbuild: f.nodeGyp },
      { ...f.config, dumpbin: f.nodeGyp }, { ...f.config, python: "relative-python.exe" },
      { ...f.config, libuvInclude: path.join(f.directory, "missing") },
    ], /descriptor|nodeGyp|msbuild|dumpbin|python|libuv/);

    const plan = windowsCorePlan(f.config, f.output, repo);
    assert.equal(plan.configure.command, process.execPath);
    assert.deepEqual(plan.configure.args.slice(0, 3), [ f.nodeGyp, "configure", `--devdir=${plan.paths.devdir}` ]);
    for (const flag of [ `--python=${f.python}`, "--msvs-version", "2022", "-Dmom_native_core=1", `-Dmom_native_uv_include=${f.libuvInclude}`, "-Dtarget_arch=x64", "-Dlibrary=shared_library" ]) {
      assert.ok(plan.configure.args.includes(flag), flag);
    }
    assert.equal(plan.build.command, f.msbuild);
    assert.equal(plan.build.args[0], plan.paths.project);
    for (const flag of [
      "/m:2", "/p:BuildProjectReferences=false", "/p:Configuration=Release", "/p:Platform=x64", "/p:VCToolsVersion=14.44.35207",
      `/p:DirectoryBuildPropsPath=${path.join(plan.paths.msbuildUserExtensions, "Directory.Build.props")}`,
      `/p:DirectoryBuildTargetsPath=${path.join(plan.paths.msbuildUserExtensions, "Directory.Build.targets")}`,
      `/p:MSBuildUserExtensionsPath=${plan.paths.msbuildUserExtensions}`,
    ]) { assert.ok(plan.build.args.includes(flag), flag); }
    assert.ok(plan.build.args.every(arg => !/\.sln$/i.test(arg)));
    for (const src of [ "native/core.cpp", "sycl/lib.h", "xmrig/crypto/randomx/randomx.cpp" ]) {
      assert.ok(plan.sourceInventory.includes(src), src);
    }
    assert.match(plan.paths.archive, /[\\/]source[\\/]build[\\/]Release[\\/]mom_native_core\.lib$/);
    assert.equal(path.dirname(plan.paths.exportedArchive), plan.output);
    assert.equal(Object.keys(plan.headerHashes).length, 6);
    assert.ok(Object.keys(plan.headerHashes).some(file => file.endsWith(path.join("uv", "version.h"))));
    for (const tool of [ f.cl, f.lib, f.ml64 ]) { assert.ok(plan.toolHashes[tool], tool); }

    assert.throws(() => windowsCorePlan(f.config, path.join(repo, ".windows-core-output"), repo), /outside/);
    const alias = path.join(f.directory, "repo-alias");
    fs.symlinkSync(repo, alias, process.platform === "win32" ? "junction" : "dir");
    assert.throws(() => windowsCorePlan(f.config, path.join(alias, "output"), repo), /outside/);
    mkdir(f.output);
    assert.throws(() => windowsCorePlan(f.config, f.output, repo), /new absolute/);

    fs.unlinkSync(path.join(f.libuvInclude, "uv/win.h"));
    assert.throws(() => validateWindowsCoreDescriptor(f.config), /win\.h/);
  });

  test("stages private junctions, rolls back partial staging, recovers exact copies, and refuses unsafe trees", t => {
    const f = fixture(t), plan = windowsCorePlan(f.config, f.output, repo), staged = stageSourceTree(plan);
    for (const name of [ "native", "sycl", "xmrig" ]) {
      assert.equal(fs.realpathSync(path.join(plan.paths.source, name)), fs.realpathSync(path.join(repo, name)));
      assert.equal(staged.junctions[name], path.join(repo, name));
    }
    assert.equal(fileHash(plan.paths.binding), fileHash(path.join(repo, "binding.gyp")));
    cleanupCoreSourceJunctions(plan, staged);

    const failPlan = windowsCorePlan(f.config, path.join(f.directory, "out-rollback"), repo);
    mkdir(failPlan.paths.binding);
    assert.throws(() => stageSourceTree(failPlan), /staged binding\.gyp is unsafe/);
    for (const name of [ "native", "sycl", "xmrig" ]) { assert.equal(fs.existsSync(path.join(failPlan.paths.source, name)), false); }
    assert.equal(fs.statSync(failPlan.paths.binding).isDirectory(), true);

    const recPlan = windowsCorePlan(f.config, path.join(f.directory, "out-recover"), repo);
    const sourceFile = path.join(repo, "native/core.cpp"), sourceHash = fileHash(sourceFile), sourceMtime = fs.statSync(sourceFile).mtimeMs;
    mkdir(recPlan.paths.source);
    for (const name of [ "native", "sycl", "xmrig" ]) {
      fs.cpSync(path.join(repo, name), path.join(recPlan.paths.source, name), { recursive: true, preserveTimestamps: true });
    }
    const recovered = stageSourceTree(recPlan);
    assert.deepEqual(recovered.recoveredCopies, [ "native", "sycl", "xmrig" ]);
    for (const name of [ "native", "sycl", "xmrig" ]) {
      assert.ok(fs.lstatSync(path.join(recPlan.paths.source, name)).isSymbolicLink());
      assert.equal(fs.realpathSync(path.join(recPlan.paths.source, name)), fs.realpathSync(path.join(repo, name)));
    }
    const marker = writeFile(path.join(recPlan.paths.build, "Release/retained.obj"), "cached object\n", { flag: "wx" });
    cleanupCoreSourceJunctions(recPlan, recovered);
    for (const name of [ "native", "sycl", "xmrig" ]) { assert.equal(fs.existsSync(path.join(recPlan.paths.source, name)), false); }
    assert.equal(fs.readFileSync(marker, "utf8"), "cached object\n");
    assert.equal(fileHash(sourceFile), sourceHash);
    assert.equal(fs.statSync(sourceFile).mtimeMs, sourceMtime);
    const restaged = stageSourceTree(recPlan);
    assert.deepEqual(restaged.recoveredCopies, []);
    cleanupCoreSourceJunctions(recPlan, restaged);

    for (const mutation of [ "changed", "extra" ]) {
      const mPlan = windowsCorePlan(f.config, path.join(f.directory, "out-" + mutation), repo), restored = path.join(mPlan.paths.source, "sycl");
      mkdir(mPlan.paths.source);
      fs.cpSync(path.join(repo, "sycl"), restored, { recursive: true, preserveTimestamps: true });
      const file = mutation === "changed" ? path.join(restored, "lib.h") : path.join(restored, "unexpected.txt");
      if (mutation === "changed") { fs.appendFileSync(file, "// unexpected\n"); } else { writeFile(file, "foreign cache data\n", { flag: "wx" }); }
      const observed = fileHash(file);
      assert.throws(() => stageSourceTree(mPlan), /differs from maintained source/);
      assert.equal(fileHash(file), observed);
    }

    const linkPlan = windowsCorePlan(f.config, path.join(f.directory, "out-links"), repo), restored = path.join(linkPlan.paths.source, "sycl");
    mkdir(linkPlan.paths.source);
    fs.cpSync(path.join(repo, "sycl"), restored, { recursive: true });
    const outsideKeep = writeFile(path.join(f.directory, "outside/keep.txt"), "keep outside\n", { flag: "wx" });
    const redirect = path.join(restored, "redirect"), linkKind = process.platform === "win32" ? "junction" : "dir";
    fs.symlinkSync(path.dirname(outsideKeep), redirect, linkKind);
    assert.throws(() => stageSourceTree(linkPlan), /link/);
    assert.equal(fs.readFileSync(outsideKeep, "utf8"), "keep outside\n");
    if (process.platform === "win32") { fs.rmdirSync(redirect); } else { fs.unlinkSync(redirect); }

    const linkedFile = path.join(restored, "lib.h"), duplicate = path.join(f.directory, "duplicate.h");
    fs.copyFileSync(path.join(repo, "sycl/lib.h"), duplicate);
    fs.unlinkSync(linkedFile);
    fs.linkSync(duplicate, linkedFile);
    assert.throws(() => stageSourceTree(linkPlan), /hard-linked/);
    fs.unlinkSync(linkedFile);

    const guardPlan = windowsCorePlan(f.config, path.join(f.directory, "out-guard"), repo), guardStaged = stageSourceTree(guardPlan);
    const redirected = path.join(guardPlan.paths.source, "native");
    if (process.platform === "win32") { fs.rmdirSync(redirected); } else { fs.unlinkSync(redirected); }
    fs.symlinkSync(path.dirname(outsideKeep), redirected, linkKind);
    assert.throws(() => cleanupCoreSourceJunctions(guardPlan, guardStaged), /refusing to remove a changed source junction/);
    assert.ok(fs.existsSync(path.join(guardPlan.paths.source, "sycl")) && fs.existsSync(path.join(guardPlan.paths.source, "xmrig")));
    assert.equal(fs.readFileSync(outsideKeep, "utf8"), "keep outside\n");
  });
});

test.describe("Windows Core explicit Intel compiler selection", () => {
  test("admits explicit Intel frontends, isolates MSBuild/CL env, and verifies Intel Windows x64 identity", t => {
    const f = fixture(t), compiler = writeFile(path.join(f.directory, "Intel Compiler/icx-cl.exe"), "Intel compiler fixture\n", { flag: "wx" });
    const intelConfig = { ...f.config, compiler }, baseline = windowsCorePlan(f.config, f.output, repo);
    assert.equal(baseline.compiler, null);
    assert.ok(!baseline.build.args.some(arg => /CLTool|UseMultiToolTask/.test(arg)));
    assert.ok(!baseline.configure.args.some(arg => arg.startsWith("-Dmom_native_intel=")));

    const plan = windowsCorePlan(intelConfig, f.output, repo);
    assert.equal(validateWindowsCoreDescriptor(intelConfig).compiler, compiler);
    assert.deepEqual(plan.configure.args.filter(arg => arg !== "-Dmom_native_intel=1"), baseline.configure.args);
    assert.ok(plan.configure.args.includes("-Dmom_native_intel=1"));
    assert.deepEqual(plan.sourceInventory, baseline.sourceInventory);
    assert.equal(plan.toolHashes[compiler], fileHash(compiler));
    assert.ok(plan.toolHashes[f.ml64] && plan.toolHashes[f.lib]);
    for (const flag of [ "/p:CLToolExe=icx-cl.exe", `/p:CLToolPath=${path.dirname(compiler)}${path.sep}`, "/p:UseMultiToolTask=false" ]) {
      assert.ok(plan.build.args.includes(flag), flag);
    }
    assert.deepEqual(plan.compiler, { command: compiler, args: [ "--version" ]});

    const badCompilers = [ "icx-cl.exe", path.join(f.directory, "missing/icx-cl.exe"), f.cl, null, "" ];
    if (process.platform !== "win32") {
      for (const name of [ "semi;colon", "percent%3B", "macro$(extra)" ]) {
        badCompilers.push(writeFile(path.join(f.directory, name, "icx-cl.exe"), "fixture"));
      }
    }
    assertThrowsEach(bad => validateWindowsCoreDescriptor({ ...f.config, compiler: bad }), badCompilers, /compiler|Intel/);

    const callerEnv = { CLToolExe: "other.exe", cltoolpath: "bad", UseMultiToolTask: "true", cl: "", Keep: "yes" };
    const plainEnv = sanitizeBuildEnvironment(callerEnv, f.python);
    assert.equal(plainEnv["CLToolExe"] ?? plainEnv["cltoolpath"] ?? plainEnv["UseMultiToolTask"] ?? plainEnv["CL"], undefined);
    assert.equal(plainEnv["Keep"], "yes");
    const intelEnv = sanitizeBuildEnvironment(callerEnv, f.python, true);
    assert.equal(intelEnv["CL"], "/Q_no-use-libirc");
    assert.equal(intelEnv["cl"], undefined);
    assert.equal(callerEnv.CLToolExe, "other.exe");

    const version = "Intel(R) oneAPI DPC++/C++ Compiler 2026.2.0 (2026.2.0.20261001)\r\nTarget: x86_64-pc-windows-msvc\r\n";
    assert.deepEqual(intelCoreCompilerVersion(version), { version: "2026.2.0", target: "x86_64-pc-windows-msvc" });
    assertThrowsEach(intelCoreCompilerVersion, [
      "", "icx-cl.exe", version.replace("Intel(R)", "Clang"), version.replace("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu"),
    ], /Intel Windows x64/);
  });
});

test.describe("Windows Core bounded tool, project, and dumpbin gates", () => {
  test("enforces literal tool invocation, clean project XML, portable env, and Windows build-only entry", t => {
    const f = fixture(t), log = path.join(f.directory, "tool.log"), calls = [];
    runTool(f.msbuild, [ "project.vcxproj", "/m:2" ], f.directory, log, (command, args, options) => {
      calls.push({ command, args, options }); return { status: 0, signal: null, error: undefined };
    }, { MOM_AOT_BUILD_ONLY: "1" }, 1234);
    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0].args, [ "project.vcxproj", "/m:2" ]);
    assert.equal(calls[0].options.cwd, f.directory);
    assert.equal(calls[0].options.timeout, 1234);
    assert.equal(calls[0].options.stdio[0], "ignore");
    assert.ok(fs.statSync(log).isFile());

    const valid = `<Project><ConfigurationType>StaticLibrary</ConfigurationType><PlatformToolset>v143</PlatformToolset><RuntimeLibrary>MultiThreaded</RuntimeLibrary><ExceptionHandling>Sync</ExceptionHandling><LanguageStandard>stdcpp20</LanguageStandard><WholeProgramOptimization>false</WholeProgramOptimization><LinkTimeCodeGeneration>false</LinkTimeCodeGeneration><PreprocessorDefinitions>MOM_NATIVE_RUNTIME</PreprocessorDefinitions><AdditionalIncludeDirectories>${f.libuvInclude};%(AdditionalIncludeDirectories)</AdditionalIncludeDirectories><ClCompile Include="native/core.cpp"/><MASM Include="native/core.asm"/></Project>`;
    const project = writeFile(path.join(f.directory, "mom_native_core.vcxproj"), valid, { flag: "wx" });
    assert.equal(inspectCoreProject(project, undefined, f.libuvInclude).bytes, Buffer.byteLength(valid));
    assertThrowsEach(xml => {
      const bad = writeFile(path.join(f.directory, `bad-${Math.random().toString(36).slice(2)}.vcxproj`), xml);
      return inspectCoreProject(bad, undefined, f.libuvInclude);
    }, [
      ...[ '<ProjectReference Include="sycl.vcxproj" />', "node.lib", "NAPI_VERSION", "v8.lib", "_HAS_EXCEPTIONS=0", "<WholeProgramOptimization>true</WholeProgramOptimization>", "/LTCG" ]
        .map(s => [ valid.replace("</Project>", s + "</Project>"), /Node\/V8\/NAPI\/SYCL|unexpected WholeProgramOptimization/ ]),
      [ valid.replace("</AdditionalIncludeDirectories>", `;${path.join(f.directory, "node/include/node")}</AdditionalIncludeDirectories>`), /implicit Node/ ],
      [ valid.replace(/<LanguageStandard>.*?<\/LanguageStandard>/, ""), /LanguageStandard/ ],
    ]);

    for (const key of [
      "CL", "_CL_", "LINK", "_LINK_", "MOM_CPU_MARCH", "cl", "_cl_", "link", "_link_", "mom_cpu_march",
      "ICXCFG", "__INTEL_PRE_CFLAGS", "__INTEL_POST_CFLAGS", "icxcfg", "__intel_pre_cflags", "__intel_post_cflags",
    ]) { assert.throws(() => validatePortableEnvironment({ [key]: "unexpected" }), new RegExp(`portable.*${key}`)); }
    assert.doesNotThrow(() => validatePortableEnvironment({ CL: "", _CL_: "", LINK: "", _LINK_: "", MOM_CPU_MARCH: "" }));

    const strippedKeys = [ "GYP_CONFIG_DIR", "gyp_generator_output", "Node_Options", "node_path", "NODE_GYP_FORCE_PYTHON", "pythonhome", "PYTHONPATH", "npm_config_python", "DirectoryBuildPropsPath" ];
    const sanitized = sanitizeBuildEnvironment({ ...Object.fromEntries(strippedKeys.map(k => [ k, "bad" ])), Keep: "yes" }, f.python);
    for (const key of strippedKeys) { assert.equal(Object.keys(sanitized).some(n => n.toLowerCase() === key.toLowerCase()), false, key); }
    assert.equal(sanitized["PYTHON"], f.python);
    assert.equal(sanitized["Keep"], "yes");

    const buildCalls = [];
    const spawn = (...a) => { buildCalls.push(a); return { status: 0, signal: null, error: undefined }; };
    assert.throws(() => buildNativeWindowsCore(f.descriptor, f.output, { MOM_AOT_BUILD_ONLY: "0", CL: "/bad" }, { spawn }), /Windows.*MOM_AOT_BUILD_ONLY/);
    if (process.platform !== "win32") {
      assert.throws(() => buildNativeWindowsCore(f.descriptor, f.output, { MOM_AOT_BUILD_ONLY: "1" }, { spawn }), /Windows.*MOM_AOT_BUILD_ONLY/);
    }
    assert.equal(buildCalls.length, 0);
    assert.equal(fs.existsSync(f.output), false);
  });

  test("audits dumpbin unresolved GPU symbols and combined x64 archive dumps", () => {
    const good = "00A 00000000 UNDEF notype External | ?algo_params@@YAXXZ\n00B 00000000 UNDEF notype External | ?pearlhash_claim@@YAXXZ\n00C 00000001 SECT3 notype External | ?local_core@@YAXXZ\n";
    assert.deepEqual(parseDumpbinSymbols(good).gpuUnresolvedReferences, [ "algo_params", "pearlhash_claim" ]);
    assert.doesNotThrow(() => parseDumpbinSymbols(good + "00D 00000001 SECT4 notype External | ?helper@gpu@@YAXXZ (void helper(gpu::type))\n"));
    assert.doesNotThrow(() => parseDumpbinSymbols(good + "00E 00000000 SECT9 notype () External | ?_Insert_node@?$_Tree_val@std@@QEAAXXZ\n"));
    assertThrowsEach(parseDumpbinSymbols, [
      good.replace(/00B[^\n]+\n/, ""),
      good + "00D 00000001 SECT4 notype External | ?algo_params@@YAXXZ\n",
      good + "00D 00000001 SECT3F2 notype External | ?c29@@YAXXZ\n",
      good + "00D 00000000 UNDEF notype External | __imp_?algo_params@@YAXXZ\n",
      good + "00D 00000000 UNDEF notype External | __imp_?c29@@YAXXZ\n",
      good + "00D 00000000 UNDEF notype External | ?v8_call@@YAXXZ\n",
      good + "00D 00000000 UNDEF notype External | ?Call@internal@node@@YAXXZ\n",
      good + "00D 00000000 UNDEF notype External | napi_create_object\n",
    ], /Windows Core/);
    assert.throws(() => parseDumpbinSymbols("x".repeat((16 << 20) + 1)), /malformed|excessive/);

    const dump = [ "Dump of file core.lib", "File Type: LIBRARY", "FILE HEADER VALUES", "             8664 machine (x64)",
      "COFF SYMBOL TABLE", "  /DEFAULTLIB:LIBCMT", good ].join("\n");
    const audit = parseDumpbinArchive(dump, 1);
    assert.deepEqual([ audit.coffTableCount, audit.machineCount, audit.x64MachineCount ], [ 1, 1, 1 ]);
    assert.deepEqual(audit.gpuUnresolvedReferences, [ "algo_params", "pearlhash_claim" ]);
    assert.throws(() => parseDumpbinArchive(dump.replace("8664 machine (x64)", "014C machine (x86)"), 1), /count mismatch/);
    assert.throws(() => parseDumpbinArchive(dump.replace("/DEFAULTLIB:LIBCMT", "/DEFAULTLIB:node.lib"), 1), /defaultlib/);
  });
});

const cloneWith = (base, mutate) => { const next = structuredClone(base); mutate(next); return next; };

test.describe("Windows Core stable MSBuild work graph cache", () => {
  test("uses one guarded cache root, refuses concurrent owners, and rejects symlinked cache/include roots", t => {
    const root = tempDir(t, "mom-win-core-cache-root-"), cache = windowsCoreCacheRoot(root);
    assert.equal(cache, windowsCoreCacheRoot(root));
    const release = acquireWindowsCoreCacheLock(cache);
    assert.throws(() => acquireWindowsCoreCacheLock(cache), /already locked/);
    release();
    assert.doesNotThrow(() => acquireWindowsCoreCacheLock(cache)());

    if (process.platform !== "win32") {
      const linkRoot = tempDir(t, "mom-win-core-cache-link-");
      fs.symlinkSync(mkdir(path.join(linkRoot, "outside")), path.join(linkRoot, "build"), "dir");
      assert.throws(() => windowsCoreCacheRoot(linkRoot), /symlink|redirected/);
      writeFile(path.join(linkRoot, "redirected/header.h"), "header\n");
      fs.symlinkSync(path.join(linkRoot, "redirected"), path.join(linkRoot, "include-link"), "dir");
      assert.equal(windowsCoreIncludeMembership([ path.join(linkRoot, "include-link") ]).complete, false);
    }
  });

  test("hashes selected MSVC, INCLUDE, and Windows SDK headers and fails closed on missing SDK identity", t => {
    const root = tempDir(t, "mom-win-core-includes-"), version = "10.0.1.0";
    const msvcInclude = path.join(root, "msvc/include"), libuvInclude = path.join(root, "libuv/include"), sdk = path.join(root, "windows-sdk");
    writeFiles(root, {
      "msvc/include/vcruntime.h": "runtime\n", "libuv/include/uv.h": "uv\n",
      ...Object.fromEntries([ "ucrt", "shared", "um", "winrt", "cppwinrt" ]
        .map(leaf => [ `windows-sdk/Include/${version}/${leaf}/${leaf}.h`, leaf + "\n" ])),
    });
    const config = { version: 1, nodeGyp: path.join(root, "node-gyp.js"), msbuild: path.join(root, "MSBuild.exe"),
      dumpbin: path.join(root, "dumpbin.exe"), python: path.join(root, "python.exe"), libuvInclude };
    const msvc = { cl: "cl.exe", lib: "lib.exe", ml64: "ml64.exe", version: "14.44.35207", include: msvcInclude };
    const environment = { INCLUDE: msvcInclude + ";" + path.join(sdk, "Include", version, "ucrt"), WindowsSdkDir: sdk, WindowsSDKVersion: version };
    const first = windowsCoreIncludeRoots(config, msvc, environment);
    assert.ok(first.complete && first.roots.includes(msvcInclude) && first.roots.includes(path.join(sdk, "Include", version, "um")));
    const rootKeys = first.roots.map(v => process.platform === "win32" ? v.toLowerCase() : v);
    assert.equal(new Set(rootKeys).size, first.roots.length);
    assert.deepEqual(windowsCoreIncludeMembership([ msvcInclude, msvcInclude + path.sep ]), windowsCoreIncludeMembership([ msvcInclude ]));
    if (process.platform === "win32") {
      assert.equal(windowsCoreIncludeMembership([ msvcInclude, msvcInclude.toUpperCase() ]).roots.length, 1);
    }
    writeFile(path.join(msvcInclude, "new-shadow.h"), "new header\n");
    const second = windowsCoreIncludeRoots(config, msvc, environment);
    assert.ok(second.complete && second.sha256 !== first.sha256);
    assert.equal(windowsCoreIncludeRoots(config, msvc, {}).complete, false);
  });

  test("excludes output, cold-control, and volatile variables while isolating tracker LIB and PSModulePath", () => {
    const first = { PATH: "tool-path", MOM_NATIVE_OUTPUT: "fresh-a", MOM_NATIVE_BUILD_OUTPUT: "a", MOM_NATIVE_BUILD_STAGE: "a",
      MOM_NATIVE_SDK: "sdk", MOM_NATIVE_UPX: "upx", MOM_NATIVE_UPX_SHA256: "hash-a", HOSTNAME: "host-a", MOM_FORCE_REBUILD: "1", MOM_NATIVE_CACHE: "0" };
    const second = { ...first, MOM_NATIVE_OUTPUT: "fresh-b", MOM_NATIVE_BUILD_OUTPUT: "b", MOM_NATIVE_BUILD_STAGE: "b",
      MOM_NATIVE_UPX_SHA256: "hash-b", HOSTNAME: "host-b", MOM_FORCE_REBUILD: "0", MOM_NATIVE_CACHE: "1" };
    const sanitized = sanitizeBuildEnvironment(first, "python.exe");
    assert.equal(windowsCoreEnvironmentSha256(sanitized), windowsCoreEnvironmentSha256(sanitizeBuildEnvironment(second, "python.exe")));
    for (const key of Object.keys(first).filter(k => k !== "PATH")) { assert.equal(Object.hasOwn(sanitized, key), false, key); }
    assertProperties(first, { MOM_NATIVE_OUTPUT: "fresh-a", MOM_FORCE_REBUILD: "1" });

    const base = { PATH: "tool-path", INCLUDE: "inc", Platform: "x64", TEMP: "C:\\t1", WT_SESSION: "a",
      GITHUB_RUN_ID: "1", SESSIONNAME: "Console", PROMPT: "$P$G", MOM_BUILD_JOBS: "2", vscode_ipc_hook: "a" };
    const hash = windowsCoreEnvironmentSha256(sanitizeBuildEnvironment(base, "python.exe"));
    const child = sanitizeBuildEnvironment({ ...base, TEMP: "C:\\t2", WT_SESSION: "b", GITHUB_RUN_ID: "2", SESSIONNAME: "RDP",
      PROMPT: "> ", MOM_BUILD_JOBS: "4", vscode_ipc_hook: "b", TMP: "x", OMP_NUM_THREADS: "4" }, "python.exe");
    assert.equal(windowsCoreEnvironmentSha256(child), hash);
    assert.equal(child["WT_SESSION"], "b");
    assertRows([[ "PATH", "other" ], [ "INCLUDE", "other" ], [ "Platform", "Win32" ]], ([ key, value ]) =>
      assert.notEqual(windowsCoreEnvironmentSha256(sanitizeBuildEnvironment({ ...base, [key]: value }, "python.exe")), hash, key));

    const libA = { PATH: "tool-path", LIB: "sdk-lib-a;intel-lib" }, libB = { ...libA, LIB: "sdk-lib-b;intel-lib" };
    assert.deepEqual(windowsCoreTrackerEnvironment(libA), { PATH: "tool-path", LIB: "" });
    assert.equal(windowsCoreEnvironmentSha256(windowsCoreTrackerEnvironment(libA)), windowsCoreEnvironmentSha256(windowsCoreTrackerEnvironment(libB)));
    assert.notEqual(windowsCoreEnvironmentSha256(sanitizeBuildEnvironment(libA, "python.exe")),
      windowsCoreEnvironmentSha256(sanitizeBuildEnvironment(libB, "python.exe")));
    assert.equal(libA.LIB, "sdk-lib-a;intel-lib");

    const systemRoot = path.resolve(os.tmpdir(), "mom-windows-system-root");
    const env = { PATH: "tool-path", lib: "sdk-lib", SystemRoot: systemRoot, pSmOdUlEpAtH: "C:\\PowerShell\\Modules", PSMODULEPATH: "C:\\WindowsPowerShell\\Modules" };
    const tracker = windowsCoreTrackerEnvironment(env);
    assert.equal(tracker["PSModulePath"], path.join(systemRoot, "System32/WindowsPowerShell/v1.0/Modules"));
    assert.deepEqual(Object.keys(tracker).filter(k => k.toUpperCase() === "PSMODULEPATH"), [ "PSModulePath" ]);
    assert.equal(tracker["LIB"], "");
    assert.equal(env.lib, "sdk-lib");
    assert.equal(windowsCoreTrackerEnvironment({ WINDIR: systemRoot })["PSModulePath"], tracker["PSModulePath"]);
    assert.equal(Object.hasOwn(windowsCoreTrackerEnvironment({ ...env, SystemRoot: "relative" }), "PSModulePath"), false);
  });

  test("tracker row projection sorts hashtable values and retains all rows under PowerShell 5", t => {
    const script = windowsCoreTrackerRowsScript();
    assert.equal((script.match(/Sort-Object -Property \{ \[string\] \$_\['Path'\] \}/g) || []).length, 3);
    assert.match(script, /\{ \[string\] \$_\['Hash'\] \} -Unique/);
    assert.doesNotMatch(script, /Sort-Object Path -Unique/);
    if (process.platform !== "win32") { t.skip("WindowsPowerShell 5 check runs on win32"); return; }

    const systemRoot = process.env["SystemRoot"] || process.env["WINDIR"];
    assert.ok(systemRoot);
    const ps = path.join(systemRoot, "System32/WindowsPowerShell/v1.0/powershell.exe");
    const command = `$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$OutputEncoding=[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding($false)
if((Get-FileHash -LiteralPath (Join-Path $PSHOME 'powershell.exe') -Algorithm SHA256).Hash.Length -ne 64){throw 'Get-FileHash unavailable'}
$prefix='C:\\repo\\'
$outputs=@(@{Path='C:\\build\\a.obj';Hash='out-a';Inputs=@(@{Path='C:\\repo\\a.cpp';Hash='src-a'},@{Path='C:\\sdk\\shared.h';Hash='hdr'},@{Path='C:\\sdk\\core.lib';Hash='lib'})},@{Path='C:\\build\\b.obj';Hash='out-b';Inputs=@(@{Path='C:\\repo\\b.cpp';Hash='src-b'},@{Path='C:\\sdk\\shared.h';Hash='hdr'})})
$script:MomBuildSnapshot=@(@{Path='C:\\tools\\cl.exe';Hash='tool-a'},@{Path='C:\\tools\\lib.exe';Hash='tool-b'},@{Path='C:\\repo\\native\\core.cpp';Hash='repo-src'})
${script}
[Console]::Out.WriteLine((ConvertTo-Json -InputObject @{Inputs=$inputs;Artifacts=$artifacts;Toolchain=$toolchain} -Compress -Depth 8))`;
    const result = spawnSync(ps, [ "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command ],
      { encoding: "utf8", timeout: 10000, windowsHide: true, env: windowsCoreTrackerEnvironment(process.env) });
    assert.equal(result.status, 0, String(result.stderr || result.error?.message));
    const snapshot = JSON.parse(result.stdout || "{}");
    assert.deepEqual([ snapshot.Inputs.length, snapshot.Artifacts.length, snapshot.Toolchain.length ], [ 4, 2, 2 ]);
    assert.ok(snapshot.Inputs.some(r => r.Path === "C:\\repo\\b.cpp") && snapshot.Inputs.some(r => r.Path === "C:\\sdk\\core.lib"));
    assert.ok(snapshot.Artifacts.some(r => r.Path === "C:\\build\\b.obj") && snapshot.Toolchain.every(r => !r.Path.startsWith("C:\\repo\\")));
  });

  test("enforces tracker dependency stability, incremental Build vs Rebuild policy, and Release cleanup", t => {
    const at = name => path.join(os.tmpdir(), name).toLowerCase();
    const [ source, header, library, objA, objB ] = [ "core.cpp", "windows.h", "core.lib", "core.obj", "new-core.obj" ].map(at);
    const before = { inputs: { [source]: "src", [header]: "hdr", [library]: "lib", [objA]: "a", [objB]: "none" }, artifacts: { [objA]: "a" }};
    const after = { inputs: { [source]: "src", [header]: "hdr", [library]: "lib", [objA]: "b", [objB]: "new" }, artifacts: { [objA]: "b", [objB]: "new" }};
    assert.doesNotThrow(() => verifyWindowsCoreTrackerInputs(before, after));
    assertThrowsEach(file => verifyWindowsCoreTrackerInputs(before, cloneWith(after, c => { c.inputs[file] = "changed"; })),
      [ source, header, library ], /compiler dependency changed during compilation/);

    const fakeRepo = path.resolve(os.tmpdir(), "mom-win-core-repo").toLowerCase();
    const key = path.join(fakeRepo, "native/core.cpp"), headerKey = path.join(fakeRepo, "native/core.h");
    const current = {
      repo: fakeRepo, staticIdentity: { sourceMembership: [ "native/core.cpp" ], recipe: "fixed" }, incrementalSafe: true,
      projectSha256: "project-hash", sourceState: { files: { "native/core.cpp": "source-a", "native/core.h": "header-a" }, graph: {}},
      sourceMtimes: { "native/core.cpp": 300, "native/core.h": 10 },
      tracker: { complete: true, artifacts: { [path.join(fakeRepo, "build/Release/core.obj")]: "obj" },
        toolchain: { [path.join(fakeRepo, "tools/cl.exe")]: "tool" }, inputs: { [key]: "source-a", [headerKey]: "header-a" }},
    };
    const state = { ...structuredClone(current), version: 1, lastSuccessMs: 200, archiveSha256: "archive-hash" };
    const decide = (next = current, extra = {}) => windowsCoreCacheDecision({ state, current: next, marker: false, projectExists: true, archiveValid: true, ...extra });
    assert.equal(decide().target, "Build");

    const edited = cloneWith(current, c => { c.sourceState.files["native/core.cpp"] = "source-b"; c.sourceMtimes["native/core.cpp"] = 400; c.tracker.inputs[key] = "source-b"; });
    assert.deepEqual(decide(edited), { configure: false, target: "Build", reason: "tracked source-only edit" });
    assert.equal(decide(cloneWith(edited, c => { c.sourceMtimes["native/core.cpp"] = 150; })).target, "Rebuild");
    assert.equal(decide(cloneWith(current, c => { c.sourceState.files["native/core.h"] = "header-b"; c.tracker.inputs[headerKey] = "header-b"; })).target, "Rebuild");
    assert.equal(decide(cloneWith(current, c => { c.staticIdentity.sourceMembership = []; c.sourceState.files = { "native/core.h": "header-a" }; })).target, "Rebuild");
    assert.equal(decide(current, { marker: true }).configure, true);
    assert.equal(decide(current, { forceRebuild: true }).target, "Rebuild");
    assert.equal(decide(current, { archiveValid: false }).target, "Rebuild");

    const root = tempDir(t, "mom-win-core-release-"), build = path.join(root, "source/build");
    writeFiles(build, { "Release/obj/orphan.obj": "orphan", "Release/outputs.write.1.tlog": "tracker", "mom_native_core.vcxproj": "project", "Debug/keep.obj": "debug" });
    clearWindowsCoreRelease(build);
    assert.equal(fs.existsSync(path.join(build, "Release")), false);
    assert.equal(fs.readFileSync(path.join(build, "mom_native_core.vcxproj"), "utf8"), "project");
    assert.equal(fs.readFileSync(path.join(build, "Debug/keep.obj"), "utf8"), "debug");
    if (process.platform !== "win32") {
      const sentinel = writeFile(path.join(root, "outside/keep.txt"), "keep");
      fs.symlinkSync(path.dirname(sentinel), path.join(mkdir(path.join(build, "Release")), "escape"), "dir");
      assert.throws(() => clearWindowsCoreRelease(build), /unsafe path/);
      assert.equal(fs.readFileSync(sentinel, "utf8"), "keep");
    }
  });

  test("read-only current-cache admission requires an unchanged tracked Build state", t => {
    const root = tempDir(t, "mom-win-core-admission-"), msvcBin = "tools/MSVC/14.44/bin/HostX64/x64";
    const include = path.join(root, "tools/MSVC/14.44/include"), libuvInclude = path.join(root, "libuv");
    const cacheRoot = path.join(root, "cache/native-windows-core/v1"), prospective = path.join(root, "prospective");
    const currentEnv = { PATH: process.env["PATH"] || "" };
    writeFiles(root, [
      "node-gyp.js", "tools/msbuild.exe", "tools/python.exe", "libuv/uv.h", "libuv/uv/win.h",
      "cache/native-windows-core/v1/source/build/mom_native_core.vcxproj",
      ...[ "dumpbin.exe", "cl.exe", "lib.exe", "ml64.exe" ].map(name => `${msvcBin}/${name}`),
    ]);
    const sdkHeader = writeFile(path.join(include, "windows.h"), "Windows SDK header\n");
    const archive = writeArchive(path.join(cacheRoot, "source/build/Release/mom_native_core.lib"), "1");
    const descriptor = writeJson(path.join(root, "descriptor.json"), {
      version: 1, nodeGyp: path.join(root, "node-gyp.js"), msbuild: path.join(root, "tools/msbuild.exe"),
      dumpbin: path.join(root, msvcBin, "dumpbin.exe"), python: path.join(root, "tools/python.exe"), libuvInclude,
    });
    const tracker = { complete: true, membership: "membership", inputs: { [sdkHeader.toLowerCase()]: fileHash(sdkHeader) },
      artifacts: {}, toolchain: {}, powershellSha256: "a".repeat(64) };
    const current = { repo, staticIdentity: { fixture: "identity" }, projectSha256: "project-hash",
      archiveSha256: fileHash(archive), sourceState: { files: {}, graph: {}}, sourceMtimes: {}, tracker, incrementalSafe: true };
    const counts = [ 0, 0, 0 ];
    const hooks = {
      root: repo, cacheRoot,
      includeRoots() { counts[0]++; return { complete: true, roots: [ include, libuvInclude ], sha256: "b".repeat(64) }; },
      trackerSnapshot() { counts[1]++; return tracker; },
      cacheView() { counts[2]++; return current; },
    };
    const check = (env = currentEnv) => windowsCoreCurrentCacheAdmission(descriptor, prospective, env, hooks);
    assert.equal(check().reusable, false);
    assert.equal(counts[2], 0);

    const statePath = writeJson(path.join(cacheRoot, "core-state.json"), { ...structuredClone(current), version: 1, lastSuccessMs: Date.now() });
    const stateBytes = fs.readFileSync(statePath);
    assert.deepEqual(check(), { reusable: true, reason: "inputs unchanged", descriptorSha256: fileHash(descriptor),
      stateSha256: fileHash(statePath), archiveSha256: fileHash(archive) });
    assert.equal(fs.existsSync(prospective), false);
    assert.deepEqual(fs.readFileSync(statePath), stateBytes);
    assert.deepEqual(counts, [ 1, 1, 1 ]);

    for (const sentinel of [ "build-in-progress.json", "build.lock" ]) {
      const file = writeFile(path.join(cacheRoot, sentinel), "{}\n");
      assert.equal(check().reusable, false);
      fs.unlinkSync(file);
    }
    tracker.complete = false;
    assert.equal(check().reusable, false);
    tracker.complete = true;

    writeFile(sdkHeader, "Changed Windows SDK header\n");
    tracker.inputs[sdkHeader.toLowerCase()] = fileHash(sdkHeader);
    assert.equal(check().reusable, false);
    writeFile(sdkHeader, "Windows SDK header\n");
    tracker.inputs[sdkHeader.toLowerCase()] = fileHash(sdkHeader);

    const originalHash = current.archiveSha256;
    current.archiveSha256 = "c".repeat(64);
    assert.equal(check().reusable, false);
    current.archiveSha256 = originalHash;
    assert.equal(check({ ...currentEnv, MOM_FORCE_REBUILD: "1" }).reusable, false);

    fs.writeFileSync(statePath, stateBytes);
    hooks.cacheView = () => { fs.appendFileSync(statePath, " "); return current; };
    assert.equal(check().reusable, false);
  });
});

const { buildLocalNativeWindowsSdk, localWindowsSdkStagePaths, profiles, buildLocalNativeWindowsHostSdk,
  windowsHostSdkPins, localWindowsLlvmSdkPaths, localWindowsLlvmDescriptorTools, verifyLocalWindowsLlvmOutput,
  buildLocalNativeWindowsLlvmSdk, localWindowsHostComponentPaths,
  buildLocalNativeWindowsHostComponent } = windowsLlvm_3;
const windowsLlvm = require("../scripts/build-native-windows-llvm-sdk");
const { archiveName, archiveSha256 } = require("../scripts/native-llvm-sdk");
const windowsIntelRuntime = require("../runtime/windows-intel-runtime.json");
const local = require("../scripts/build-local-native-sdk");
const rocm = require("../scripts/build-local-native-rocm-sdk");
const acpp = require("../scripts/build-local-native-acpp-sdk");

const repo_1 = fs.realpathSync(path.resolve(__dirname, ".."));

/** Inert public-boundary fixtures only; no downloads, compilers, GPU, VM or full application build run. */
function fixture_4(t, options = {}) {
  const { base, workspace, support } = workspaceFixture(t, "sdk"), tools = toolsFixture(),
    output = path.join(workspace, "windows-sdk-stage"), paths = localWindowsSdkStagePaths(workspace, output),
    { compilerFetch, compilerSources, buildInputs, llvmSdk } = support,
    linuxSdk = { workspace, compilerFetch, compilerSources, buildInputs, llvmSdk, jobs: 2 },
    host = hostSdk(workspace, "e", "b", "c", "d"), windowsHostSdk = { workspace, ...host },
    ioRoot = path.join(base, "controller/io"), hermesRoot = path.join(base, "controller/hermes"),
    controllerSupport = supportFixture(ioRoot, hermesRoot, "f".repeat(64), "1".repeat(64)),
    windowsLlvm = { workspace, output: path.join(workspace, "windows-llvm-sdk/output"), descriptor: path.join(workspace, "windows-llvm-sdk/descriptor.json") },
    windowsDpcppSdk = { workspace, jobs: 2, component: { root: path.join(workspace, "windows-dpcpp-sdk/component") }},
    hostComponentRoot = path.join(workspace, "windows-host-component/component"),
    windowsHostComponent = { workspace, jobs: 2, componentRoot: hostComponentRoot,
      component: { runtimeInputs: { amdhip64: path.join(hostComponentRoot, "runtime/amdhip64.lib") }},
      amdhip64: { amdhip64: path.join(workspace, "windows-host-component/amdhip/amdhip64.lib") }},
    coreArchive = path.join(base, "core/cpu-core.lib"), coreDir = path.dirname(coreArchive), { calls, record, dependencies: defaults } = coordinator(tools),
    input = { workspace, tools, linuxSdk, controllerSupport, coreArchive, output };
  fs.mkdirSync(coreDir); fs.writeFileSync(coreArchive, "fixture core bytes\n"); fs.writeFileSync(path.join(coreDir, "inputs.json"), "{}\n");
  const llvmDescriptor = { version: 1, tools: { clangCl: "/fixture/icx-cl", lldLink: "/fixture/lld-link", llvmNm: "/fixture/llvm-nm",
    clangResourceInclude: "/fixture/clang-resource" },
  windowsSdk: { sourceRoot: "/fixture/windows-sdk/source", overlay: "/fixture/windows-sdk/overlay.yaml", includeRoots: [ "/fixture/windows-sdk/include" ],
    libraryRoots: [ "/fixture/windows-sdk/lib" ], msvcLibraries: [ "/fixture/windows-sdk/lib/msvcrt.lib" ],
    ucrtLibraries: [ "/fixture/windows-sdk/lib/ucrt.lib" ],
    importLibraries: [ "/fixture/windows-sdk/lib/kernel32.lib" ]}};
  const hermesCompiler = path.join(support.hermesSdk, "build/bin/shermes"),
    admittedController = { id, io: { libraries: { sourceInclude: "/fixture/openssl/include", ssl: "/fixture/openssl/libssl.a",
      crypto: "/fixture/openssl/libcrypto.a", libuv: "/fixture/io/libuv.lib", zlib: "/fixture/io/zlib.lib" }},
    hermes: { hermes: { source: "/fixture/hermes/source", build: "/fixture/hermes/build" },
      intelRuntime: { libRoot: "/fixture/windows-sdk/lib",
        libraries: { msvcrt: "/fixture/windows-sdk/lib/msvcrt.lib" }}},
    hermesInput: { root: hermesRoot, localBuildId: id, handoffSha256: controllerSupport.hermes.handoffSha256 }},
    admittedGpu = { workspace, cudaRoot: "/fixture/cuda",
      cudaImages: { include: "/fixture/cuda-images/cuda-images.inc" },
      hip: { include: "/fixture/hip/include" }, tools: { toolRoot: "/fixture/llvm/bin" }},
    makeProfiles = () => Object.fromEntries(profiles.map(profile => {
      const config = { version: 1, profile }, configBytes = Buffer.from(JSON.stringify(config) + "\n");
      return [ profile, { config, configBytes, configSha256: sha256(configBytes) }];
    }));
  if (options.occupied) { fs.mkdirSync(output); fs.writeFileSync(path.join(output, "operator-data"), "keep me\n"); }
  const dependencies = {
    ...defaults,
    resolveTools(environment) { record("tools", environment["MOM_BUILD_JOBS"]); return tools; },
    prepareWindowsSources(root) {
      record("sources", root); return { workspace, root: path.join(workspace, "windows-sources"),
        receipt: path.join(workspace, "windows-sources/sources.json"), receiptSha256: "2".repeat(64) };
    },
    async buildHostSdk(args, optionsArg) { record("host-sdk", args.workspace, optionsArg.environment["MOM_BUILD_JOBS"]); return windowsHostSdk; },
    admitHostSdk(root, pins) { record("host-admit", root); return { root, pins }; },
    admitControllerSupport(value) { record("controller", value.localBuildId); return admittedController; },
    buildWindowsLlvm(args) { record("llvm", args.hermes.localBuildId, args.windowsHostSdk.root); return windowsLlvm; },
    buildDpcppSdk(args) {
      record("dpcpp", args.controllerSupport.localBuildId);
      assert.deepEqual(args, { workspace, tools, windowsHostSdk: host, windowsLlvm, controllerSupport });
      return windowsDpcppSdk;
    },
    async buildHostComponent(args) { record("host-component", args.hermes.localBuildId); return windowsHostComponent; },
    composeGpuConfigs(args) {
      record("gpu-configs", args.windowsSourceSha256);
      return { profiles: makeProfiles(), admitted: admittedGpu, buildOnly: true, executed: false, publicationQualified: false };
    },
    buildGpu(configFile, outputDir, environment) {
      const config = readFixture(configFile), profile = config.profile;
      record("gpu", profile, environment["MOM_BUILD_JOBS"]);
      fs.mkdirSync(outputDir, { mode: 0o700 });
      if (options.failGpu) { fs.writeFileSync(path.join(outputDir, "partial.log"), "preserve partial\n"); throw new Error("fixture GPU failure"); }
      const receipt = { version: 1, profile, factory: "mom_native_gpu_" + profile.replaceAll("-", "_"), configFile,
        configSha256: fileHash(configFile), sourceState: {}, sdkInputs: {}, objects: []};
      fs.writeFileSync(path.join(outputDir, "result.json"), JSON.stringify(receipt, null, 2) + "\n"); return receipt;
    },
    readLinuxHermes(file) { record("linux-hermes", file); return { artifacts: { compiler: hermesCompiler }, files: { [hermesCompiler]: "3".repeat(64) }}; },
    readJson(file) { return file === windowsLlvm.descriptor ? llvmDescriptor : readFixture(file); },
    admitApplication(app) { record("application", app.core, app.gpuReceipts.length); return { core: app.core, graphs: profiles.map(profile => ({ profile })), files: {}}; },
    reviewNotices() { record("notices"); return { notice: { sha256: fileHash(path.join(repo_1, "THIRD-PARTY-NOTICES.txt")) }}; },
  };
  return { base, workspace, support, output, paths, tools, linuxSdk, input, dependencies, calls, coreArchive, admittedGpu };
}

describe("Local Windows SDK/application graph coordinator", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("enforces memory scope before inspecting input or resolving tools", async () => {
    const { calls, record, dependencies } = coordinator({});
    dependencies.verifyScope = () => { record("scope"); throw new Error("scope absent"); };
    await assert.rejects(buildLocalNativeWindowsSdk(null, dependencies), /scope absent/);
    assert.deepEqual(calls, [{ name: "scope", args: []}]);
  });

  test("runs local adapters in order, builds all five profiles and writes a reader-validated release descriptor", async t => {
    const f = fixture_4(t), result = await buildLocalNativeWindowsSdk(f.input, f.dependencies), stages = f.calls
      .filter(row => [ "host-sdk", "llvm", "dpcpp", "host-component", "gpu" ].includes(row.name))
      .map(row => row.name);
    assert.deepEqual(stages, [ "host-sdk", "llvm", "dpcpp", "host-component", ...profiles.map(() => "gpu") ]);
    assert.deepEqual(f.calls.filter(row => row.name === "gpu").map(row => row.args[0]), profiles);
    assert.ok(f.calls.every(row => row.name !== "gpu" || row.args[1] === "2"));
    assertFields(result, { workspace: f.workspace, root: f.output, jobs: 2, buildOnly: true, compiled: true, executed: false });
    assert.equal(Object.hasOwn(result, "runAttempt"), false); assert.equal(result.configFile, f.paths.configFile);
    const config = readFixture(result.configFile), notices = path.join(repo_1, "THIRD-PARTY-NOTICES.txt");
    assertFields(config.notices, { path: notices, sha256: fileHash(notices) });
    assert.equal(config.application.core, f.coreArchive);
    assert.equal(config.application.sdk.dpcppComponent, path.join(f.workspace, "windows-dpcpp-sdk/component"));
    assert.equal(config.application.sdk.hipDriverLibrary, path.join(f.workspace, "windows-host-component/component/runtime/amdhip64.lib"));
    assert.deepEqual(config.application.gpuReceipts.map((file) => path.basename(path.dirname(file))), profiles);
    assert.deepEqual(fs.readdirSync(f.paths.gpuConfigs).sort(), profiles.map(profile => profile + ".json").sort());
    assert.deepEqual(fs.readdirSync(f.paths.gpuOutputs).sort(), [ ...profiles ].sort());
    assertRows([ "host-admit", "controller", "sources" ], (name) =>
      assert.equal(f.calls.filter(row => row.name === name).length, 2, name));
  });

  test("preserves an occupied stage root and rejects it before producers", async t => {
    const f = fixture_4(t, { occupied: true });
    await assert.rejects(buildLocalNativeWindowsSdk(f.input, f.dependencies), /fresh workspace-owned directory/);
    assert.equal(fs.readFileSync(path.join(f.output, "operator-data"), "utf8"), "keep me\n");
    assert.deepEqual(f.calls.map(row => row.name), [ "scope" ]);
  });

  test("preserves a partial profile build and never reuses that unknown stage root", async t => {
    const f = fixture_4(t, { failGpu: true });
    await assert.rejects(buildLocalNativeWindowsSdk(f.input, f.dependencies), /fixture GPU failure/);
    const profile = profiles[0];
    assert.ok(profile);
    const partial = path.join(f.paths.gpuOutputs, profile, "partial.log");
    assert.equal(fs.readFileSync(partial, "utf8"), "preserve partial\n");
    await assert.rejects(buildLocalNativeWindowsSdk(f.input, f.dependencies), /fresh workspace-owned directory/);
    assert.equal(fs.readFileSync(partial, "utf8"), "preserve partial\n");
  });
});

const receipt = { version: 1, target: "windows-host", status: "PASS", original: true };
const originalReceipt = JSON.stringify(receipt) + "\n";

function fixture_1(t, options = {}) {
  const { workspace } = workspaceFixture(t, "host-sdk"), root = path.join(workspace, "windows-host-sdk"),
    archives = path.join(root, "archives"), sdk = path.join(root, "sdk");
  if (options.warm) {
    write(path.join(archives, "fetch.json"), originalReceipt);
    writeSdkReceipts(sdk);
  }
  const f = { workspace, root, archives, sdk };
  const { calls, value } = dependencies(f, options);
  return { ...f, calls, build: overrides => buildLocalNativeWindowsHostSdk({ workspace }, { ...value, ...overrides }) };
}

function writeSdkReceipts(root) {
  fs.mkdirSync(root);
  for (const [ name,
    content ] of Object.entries({ "result.json": "original result\n", "sdk.json": "original descriptor\n",
      "files.json": "original inventory\n", "vfs-overlay.json": "original overlay\n" })) {
    fs.writeFileSync(path.join(root, name), content, { flag: "wx", mode: 0o444 });
  }
}

/** Mock public acquire/prepare boundaries; fixtures never fetch archives or run extraction tools. */
function dependencies(f, options = {}) {
  const calls = [], stage = traceStages(calls);
  return { calls, value: {
    verifyScope: stage("scope", () => undefined),
    fetchArchives: stage("fetch", async (output, environment, allowNetwork) => {
      assert.equal(output, f.archives); assert.equal(allowNetwork, true);
      assert.equal(environment["MOM_AOT_BUILD_ONLY"], "1"); fs.mkdirSync(output);
      fs.writeFileSync(path.join(output, "fetch.json"), JSON.stringify(receipt) + "\n", { mode: 0o444 });
      return { ...receipt };
    }),
    verifyArchives: stage("verify", (output) => {
      assert.equal(output, f.archives);
      const current = readJson(path.join(output, "fetch.json"));
      return options.changeProof && calls.filter(call => call === "verify").length > 1 ? { ...current, altered: true } : current;
    }),
    prepareSdk: stage("prepare", (archives, output, environment) => {
      assert.equal(archives, f.archives); assert.equal(output, f.sdk);
      assert.equal(environment["MOM_AOT_BUILD_ONLY"], "1"); writeSdkReceipts(output);
      return { ignored: "the unchanged files on disk are authoritative" };
    }),
    readSdk: stage("admit", (root, pins) => {
      assert.equal(root, f.sdk); assert.deepEqual(pins, windowsHostSdkPins(root));
      if (options.admissionError) { throw new Error("shared reader rejected fixture"); }
      return { root, pins, sharedAdmission: true, result: { fetchReceipt: { path: options.wrongArchiveBinding ? "/foreign/fetch.json" : path.join(f.archives, "fetch.json"),
        sha256: fileHash(path.join(f.archives, "fetch.json")) }}};
    }) }};
}

describe("Local Windows host-SDK producer adapter", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("runs the scope guard before inspecting input or admitting a workspace", async () => {
    const calls = [], stage = traceStages(calls);
    await assert.rejects(buildLocalNativeWindowsHostSdk(null, {
      verifyScope: stage("scope", () => { throw new Error("scope missing"); }),
      admitWorkspace: stage("workspace", () => { throw new Error("must not inspect workspace"); }),
    }), /scope missing/);
    assert.deepEqual(calls, [ "scope" ]);
  });

  test("fetches once, invokes the maintained SDK producer and admits exact original receipt pins", async t => {
    const f = fixture_1(t), result = await f.build();
    assert.deepEqual(f.calls, [ "scope", "fetch", "verify", "prepare", "admit", "verify" ]);
    assert.equal(result.workspace, f.workspace); assert.equal(result.root, f.sdk); assert.equal(result.archiveRoot, f.archives);
    assert.deepEqual(result.pins, windowsHostSdkPins(f.sdk)); assert.equal(result.admitted.sharedAdmission, true);
    assert.equal(result.source.original, true); assert.equal(result.buildOnly, true); assert.equal(result.compiled, false);
    assert.equal(result.publicationQualified, false); assert.equal(Object.hasOwn(result, "runAttempt"), false);
    assert.equal(fs.readFileSync(result.fetchReceipt, "utf8"), originalReceipt);
  });

  test("warm reuse re-verifies both immutable archives and SDK contents without fetching or rebuilding", async t => {
    const f = fixture_1(t, { warm: true });
    const result = await f.build();
    assert.deepEqual(f.calls, [ "scope", "verify", "admit", "verify" ]);
    assert.equal(result.fetchReceiptSha256, fileHash(path.join(f.archives, "fetch.json")));
    assert.deepEqual(result.pins, windowsHostSdkPins(f.sdk));
  });

  fixtureTest("preserves and rejects unknown or incomplete workspace state", fixture_1, async (f) => {
    fs.mkdirSync(f.root); fs.writeFileSync(path.join(f.root, "operator-data"), "preserve me");
    await assert.rejects(f.build(), /unknown entries/);
    assert.equal(fs.readFileSync(path.join(f.root, "operator-data"), "utf8"), "preserve me");
    assert.deepEqual(f.calls, [ "scope" ]);
  });

  fixtureTest("rejects stale archive proof before preparing or handing off the SDK", fixture_1, async (f) => {
    fs.mkdirSync(f.root); fs.mkdirSync(f.archives); fs.writeFileSync(path.join(f.archives, "fetch.json"), "stale\n");
    const deps = { verifyArchives() { f.calls.push("verify"); throw new Error("stale archive cohort"); } };
    await assert.rejects(f.build(deps), /stale archive cohort/);
    assert.deepEqual(f.calls, [ "scope", "verify" ]); assert.equal(fs.existsSync(f.sdk), false);
    assert.equal(fs.readFileSync(path.join(f.archives, "fetch.json"), "utf8"), "stale\n");
  });

  testCases([
    [ "fails closed on an occupied invalid SDK and leaves its bytes untouched", { admissionError: true },
      /shared reader rejected/, [ "scope", "verify", "admit" ]],
    [ "requires the admitted SDK result to name the exact unchanged source receipt", { wrongArchiveBinding: true },
      /lost original archive binding/, [ "scope", "verify", "admit", "verify" ]],
  ], async (t, options, pattern, expected) => {
    const f = fixture_1(t, { warm: true, ...options });
    await assert.rejects(f.build(), pattern);
    assert.deepEqual(f.calls, expected);
    assert.equal(fs.readFileSync(path.join(f.sdk, "result.json"), "utf8"), "original result\n");
  });

  test("rejects source-receipt drift across admission without returning pins", async t => {
    const f = fixture_1(t, { changeProof: true });
    await assert.rejects(f.build(), /changed or lost original archive binding/);
    assert.deepEqual(f.calls, [ "scope", "fetch", "verify", "prepare", "admit", "verify" ]);
    assert.equal(fs.existsSync(path.join(f.sdk, "result.json")), true);
  });
});

function fixture_2(t) {
  const { base: root, workspace, support } = workspaceFixture(t, "llvm-sdk"),
    hermesRoot = mkdir(path.join(root, "hermes")), windowsHostSdk = hostSdk(workspace, "1", "2", "3", "4"),
    bin = mkdir(path.join(workspace, "llvm21/sdk/bin")),
    compilerBin = mkdir(path.join(root, "intel/compiler/2026.2/bin")),
    resource = mkdir(path.join(root, "intel/compiler/2026.2/lib/clang/23/include")),
    exec = (file, bytes = path.basename(file)) => write(file, bytes, 0o700);
  mkdir(windowsHostSdk.root);
  mkdir(support.buildInputs);
  const lld = exec(path.join(bin, "lld")), llvmNm = exec(path.join(bin, "llvm-nm")), compiler = exec(path.join(compilerBin, "icx-cl"));
  fs.symlinkSync("lld", path.join(bin, "lld-link"));
  const tools = Object.fromEntries(Object.entries({
    git: path.join(root, "git"), cmake: path.join(root, "cmake"), ninja: path.join(root, "ninja"),
    systemdRun: path.join(root, "systemd-run"), cc: path.join(compilerBin, "icx"), cxx: path.join(compilerBin, "icpx"),
  }).map(([ k, f ]) => [ k, exec(f) ]));
  const admission = {
    version: 1, role: "linux-llvm21-source-sdk", stage: "audited", buildOnly: true, compiled: true,
    executed: false, publicationQualified: false,
    sdk: { path: path.join(workspace, "llvm21/sdk"), snapshot: { files: {
      "bin/lld": { type: "file", bytes: fs.statSync(lld).size, sha256: fileHash(lld) },
      "bin/lld-link": { type: "symlink", target: "lld" },
      "bin/llvm-nm": { type: "file", bytes: fs.statSync(llvmNm).size, sha256: fileHash(llvmNm) },
    }}},
  };
  const input = { workspace, windowsHostSdk, hermes: { root: hermesRoot, localBuildId, handoffSha256: "5".repeat(64) }, tools };
  const receipt = { target: "build", archives: { llvm: { path: path.join(support.buildInputs, archiveName), sha256: archiveSha256 }}};
  const { calls, record, dependencies: defaults } = coordinator({ ...tools });
  const dependencies = {
    ...defaults,
    verifyArchives(archiveRoot) { record("archives", archiveRoot); return receipt; },
    verifyLinuxLlvm(llvmRoot) { record("linux", llvmRoot); return admission; },
    composeDescriptor(val) {
      record("compose", val);
      return {
        descriptor: { version: 1, source: val.hermesExpectation.localBuildId, clangClSha256: val.tools.clangCl.sha256 },
        provenance: { status: "PASS", source: val.hermesExpectation.handoffSha256, clangClSha256: val.tools.clangCl.sha256 },
      };
    },
    configure(descriptor, archive, output, cmakeTools, jobs, env) {
      record("configure", descriptor, archive, output, cmakeTools, jobs, env);
      writeJson(path.join(output, "result.json"), { plan: { output, descriptorFile: descriptor, archive, jobs, tools: cmakeTools }});
    },
    buildPhase(output, phase, env) { record("build", output, phase, env); },
    audit(output, env) { record("audit", output, env); return {}; },
    verify(output, env) { record("verify", output, env); return { role: "verified" }; },
    verifyOutputInventory(output, res) { assert.equal(res.plan.output, output); },
  };
  return { workspace, support, bin, compiler, resource, tools, input, admission, calls, dependencies };
}

describe("Local Windows LLVM SDK coordinator", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("guards scope, pins Linux Intel/LLVM tools and verifies the public output phase inventory", t => {
    assertScopeFirst(deps => buildLocalNativeWindowsLlvmSdk(null, deps));

    const f = fixture_2(t), dt = localWindowsLlvmDescriptorTools(f.tools, f.admission);
    assert.deepEqual([ dt.clangCl.path, dt.clangCl.sha256, dt.clangResourceInclude, dt.lldLink.path, dt.lldLink.linkTarget, dt.llvmNm.sha256 ],
      [ f.compiler, fileHash(f.compiler), f.resource, path.join(f.bin, "lld-link"), "lld", f.admission.sdk.snapshot.files["bin/llvm-nm"].sha256 ]);
    assert.notEqual(dt.clangCl.sha256, windowsIntelRuntime.compiler.sha256);
    assert.deepEqual(require("../scripts/native-windows-application").llvmToolPaths(dt), {
      clangCl: f.compiler, lldLink: path.join(f.bin, "lld-link"), llvmNm: path.join(f.bin, "llvm-nm"), clangResourceInclude: f.resource,
    });
    const redirected = structuredClone(f.admission);
    redirected.sdk.snapshot.files["bin/lld-link"].target = "outside";
    assert.throws(() => localWindowsLlvmDescriptorTools(f.tools, redirected), /alias differs from its admitted SDK snapshot/);

    const invRoot = plainTempDir(t, "mom-local-windows-llvm-inv-");
    const plan = Object.fromEntries([ "archiveCopy", "source", "build", "overlay", "sourceOptionsFile", "ruleOverride", "toolchainFile" ]
      .map(name => [ name, path.join(invRoot, name === "archiveCopy" ? archiveName : name) ]));
    mkdir(path.join(invRoot, "source"));
    mkdir(path.join(invRoot, "build"));
    const invFiles = [
      archiveName, "overlay", "sourceOptionsFile", "ruleOverride", "toolchainFile", "plan.json", "result.json",
      "producer-snapshot.js", "extract.log", "configure.log", "build-state.json", "result-current.json",
      "admitted.json", "admitted-objects.json",
      ...windowsLlvm.buildPhases.flatMap(p => [ `build-${p.name}-${localBuildId}.log`, `phase-${p.name}-${localBuildId}.json` ]),
    ];
    for (const name of invFiles) { write(path.join(invRoot, name), "fixture"); }
    verifyLocalWindowsLlvmOutput(invRoot, plan, localBuildId);
    const extra = write(path.join(invRoot, "unknown"), "preserve");
    assert.throws(() => verifyLocalWindowsLlvmOutput(invRoot, plan, localBuildId), /contains unknown entries/);
    assert.equal(fs.readFileSync(extra, "utf8"), "preserve");
  });

  test("configures once, runs every phase in order and warm-reuses across job counts without restamping", t => {
    const f = fixture_2(t), first = buildLocalNativeWindowsLlvmSdk(f.input, f.dependencies),
      paths = localWindowsLlvmSdkPaths(f.workspace), configure = f.calls.find(c => c.name === "configure");
    assert.deepEqual(configure?.args.slice(0, 5),
      [ paths.descriptor, paths.archive, paths.output, { cmake: f.tools.cmake, ninja: f.tools.ninja }, 2 ]);
    assert.deepEqual(f.calls.filter(c => c.name === "build").map(c => c.args[1]), windowsLlvm.buildPhases.map(p => p.name));
    assert.deepEqual([ "audit", "verify" ].map(n => f.calls.filter(c => c.name === n).length), [ 1, 1 ]);
    assert.deepEqual([ first.jobs, first.reused, first.buildOnly, first.archive ],
      [ 2, false, true, path.join(f.support.buildInputs, archiveName) ]);
    assert.equal(readBuildJson(paths.descriptor).source, f.input.hermes.localBuildId);
    assert.ok(fs.readFileSync(paths.provenance, "utf8").includes(f.input.hermes.handoffSha256));
    assert.deepEqual(fs.readdirSync(paths.root).sort(), [ "descriptor.json", "output", "provenance.json" ]);
    assert.equal(Object.hasOwn(first, "runAttempt"), false);

    const before = f.calls.length, second = buildLocalNativeWindowsLlvmSdk(f.input, f.dependencies);
    assert.deepEqual([ second.descriptorSha256, second.reused ], [ first.descriptorSha256, true ]);
    assert.deepEqual(f.calls.slice(before).map(c => c.name).filter(n => [ "configure", "build", "audit", "verify" ].includes(n)), [ "verify" ]);

    const jobs = fixture_2(t), jPaths = localWindowsLlvmSdkPaths(jobs.workspace);
    buildLocalNativeWindowsLlvmSdk(jobs.input, { ...jobs.dependencies, environment: { MOM_BUILD_JOBS: "3" }});
    assert.equal(readBuildJson(path.join(jPaths.output, "result.json")).plan.jobs, 3);
    const warmJobs = buildLocalNativeWindowsLlvmSdk(jobs.input, { ...jobs.dependencies, environment: { MOM_BUILD_JOBS: "5" }});
    assert.deepEqual([ warmJobs.reused, warmJobs.jobs, jobs.calls.filter(c => c.name === "configure").length ], [ true, 5, 1 ]);
    assert.equal(readBuildJson(path.join(jPaths.output, "result.json")).plan.jobs, 3);
  });

  test("rejects changed icx-cl hashes, unknown/partial/stale outputs, mismatched tools and mid-build archive drift", t => {
    const changed = fixture_2(t), built = buildLocalNativeWindowsLlvmSdk(changed.input, changed.dependencies),
      verifies = changed.calls.filter(c => c.name === "verify").length;
    fs.appendFileSync(changed.compiler, "replacement bytes");
    assert.throws(() => buildLocalNativeWindowsLlvmSdk(changed.input, changed.dependencies), /descriptor is stale/);
    assert.equal(fs.existsSync(path.join(built.output, "result.json")), true);
    assert.equal(changed.calls.filter(c => c.name === "verify").length, verifies);
    assert.equal(changed.calls.filter(c => c.name === "compose").at(-1)?.args[0].tools.clangCl.sha256, fileHash(changed.compiler));

    const f1 = fixture_2(t), p1 = localWindowsLlvmSdkPaths(f1.workspace), unk = write(path.join(p1.root, "unknown"), "preserve");
    assert.throws(() => buildLocalNativeWindowsLlvmSdk(f1.input, f1.dependencies), /contains unknown entries/);
    assert.equal(fs.readFileSync(unk, "utf8"), "preserve");
    fs.unlinkSync(unk);
    write(p1.descriptor, "partial\n");
    assert.throws(() => buildLocalNativeWindowsLlvmSdk(f1.input, f1.dependencies), /incomplete or contains unknown entries/);
    assert.equal(fs.readFileSync(p1.descriptor, "utf8"), "partial\n");

    const f2 = fixture_2(t), good = buildLocalNativeWindowsLlvmSdk(f2.input, f2.dependencies);
    rewriteReadOnly(good.descriptor, fs.readFileSync(good.descriptor, "utf8") + "stale\n");
    assert.throws(() => buildLocalNativeWindowsLlvmSdk(f2.input, f2.dependencies), /descriptor is stale/);
    assert.ok(fs.readFileSync(good.descriptor, "utf8").endsWith("stale\n"));

    const f3 = fixture_2(t), b3 = buildLocalNativeWindowsLlvmSdk(f3.input, f3.dependencies);
    assert.throws(() => buildLocalNativeWindowsLlvmSdk(f3.input, {
      ...f3.dependencies, verify() { throw new Error("stale public admission"); },
    }), /stale public admission/);
    assert.equal(fs.existsSync(path.join(b3.output, "result.json")), true);

    const f4 = fixture_2(t);
    assert.throws(() => buildLocalNativeWindowsLlvmSdk({ ...f4.input, tools: { ...f4.tools, cmake: "/other/cmake" }}, f4.dependencies),
      /differ from the current pinned selection/);
    assert.equal(fs.existsSync(localWindowsLlvmSdkPaths(f4.workspace).root), false);

    const f5 = fixture_2(t), origArch = f5.dependencies.verifyArchives;
    let checks = 0;
    f5.dependencies.verifyArchives = root => ++checks === 1 ? origArch(root) : { ...origArch(root), changed: true };
    assert.throws(() => buildLocalNativeWindowsLlvmSdk(f5.input, f5.dependencies), /inputs changed during production/);
    assert.ok(fs.existsSync(localWindowsLlvmSdkPaths(f5.workspace).descriptor) &&
      fs.existsSync(localWindowsLlvmSdkPaths(f5.workspace).output));
  });
});

const producerStageNames = [
  "resources", "comgr-configure", "comgr-build", "hiprtc-source", "hiprtc-build",
  "cudart-download", "cudart-prepare", "amdhip-prepare", "acpp-build", "export",
];

function fixture_3(t) {
  const { base, workspace, support } = workspaceFixture(t, "host-component"),
    dpcpp = local.localDpcppCudaState(support), paths = localWindowsHostComponentPaths(workspace, "fixture.zip"),
    rocmPaths = rocm.localRocmSdkPaths(workspace), acppPaths = acpp.localAcppSdkPaths(workspace),
    targetLlvm = windowsLlvm_3.localWindowsLlvmSdkPaths(workspace),
    windowsHostSdk = hostSdk(workspace, "1", "2", "3", "4"),
    hermesRoot = mkdir(path.join(base, "windows-hermes")),
    tools = toolsFixture("/fixture", "/fixture/intel"),
    input = { workspace, windowsHostSdk, hermes: { root: hermesRoot, localBuildId, handoffSha256: "5".repeat(64) }, tools },
    archiveBytes = Buffer.from("pinned-cudart"), archiveSha256 = sha256Text(archiveBytes),
    calls = [], component = { files: { fixture: true }, provenance: { localBuildId }},
    generationId = "11111111-2222-4333-8444-555555555555";
  for (const dir of [
    support.llvmSdk, dpcpp.dpcppRoot, path.join(dpcpp.cudaRoot, "include"), rocmPaths.source,
    rocmPaths.hipHeadersRoot, rocmPaths.resourcesRoot, rocmPaths.sdkRoot, rocmPaths.hostSdkRoot, rocmPaths.runtimeOutput,
  ]) { mkdir(dir); }
  write(dpcpp.manifest, "{}\n");
  const stage = traceStages(calls);
  let amdhipBuildId;
  const dependencies = {
    environment: { MOM_BUILD_JOBS: "2" },
    verifyScope: stage("scope", () => undefined),
    resolveTools: stage("tools", () => tools),
    readWindowsHostSdk: stage("host-sdk", (root, pins) => {
      assert.equal(root, windowsHostSdk.root);
      assert.deepEqual(pins, windowsHostSdk.pins);
      return { root, pins };
    }),
    readHermes: stage("hermes", (root, expected) => { assert.equal(root, hermesRoot); return { ...expected, intelRuntime: { libraries: {}}}; }),
    verifyLinuxLlvm: stage("linux-llvm", (root) => {
      assert.equal(root, support.llvmSdk);
      return {
        role: "linux-llvm21-source-sdk", stage: "audited", buildOnly: true, compiled: true,
        executed: false, publicationQualified: false, sdk: { path: path.join(support.llvmSdk, "sdk"), snapshot: { files: {}}},
      };
    }),
    auditRocmComgrInputs: stage("rocm-inputs", (ctx) => {
      assert.equal(ctx.workspace, workspace);
      const state = rocm.localRocmBuildState(ctx);
      return { state, hip: { include: state.hipIncludeRoot }, comgr: { sources: true }, receipt: { source: "pinned" }};
    }),
    auditDpcppCuda: stage("dpcpp-cuda", (state, manifest) => {
      assert.equal(state.manifest, dpcpp.manifest);
      assert.deepEqual(manifest, {});
      return { manifest: state.manifest };
    }),
    prepareAcppSources: stage("acpp-sources", (ctx) => {
      assert.equal(ctx.paths.preparedCheckout, acppPaths.preparedCheckout);
      mkdir(acppPaths.preparedCheckout);
      return { sources: true, prepared: true };
    }),
    verifyAcppSource: stage("verify-acpp-source", () => ({ revision: "da2463e45aa90aa36306c45abcfc05b87de51bc6" })),
    buildWindowsLlvm: stage("windows-llvm", (selected) => {
      assert.equal(selected.workspace, workspace);
      return windowsLlvmFixture(workspace, { version: 1, localBuildId }, calls.filter(name => name === "windows-llvm").length > 1);
    }),
    buildResources: stage("resources", (cfg, out, env) => {
      assert.equal(cfg.target, "win32");
      assert.equal(env?.["MOM_BUILD_JOBS"], "2");
      mkdir(path.join(out, "install"));
      write(path.join(out, "result.json"), "resource\n");
      return { version: 1, target: "win32" };
    }),
    verifyDeviceResources: stage("device-resources", (receipt, install) => {
      assert.equal(install, path.join(path.dirname(receipt), "install"));
      return { sha256: fileHash(receipt) };
    }),
    configureComgr: stage("comgr-configure", (cfg, env) => {
      assert.equal(cfg.jobs, 2);
      assert.equal(env?.["MOM_AOT_BUILD_ONLY"], "1");
      mkdir(cfg.output);
      return { version: 1, role: "windows-comgr-static-host", stage: "configured" };
    }),
    buildComgr: stage("comgr-build", (out) => { write(path.join(out, "result.json"), "comgr\n"); }),
    prepareHiprtcSource: stage("hiprtc-source", (src, out) => { assert.equal(src, path.join(rocmPaths.source, "roots/clr")); return mkdir(out); }),
    verifyHiprtcSource: stage("verify-hiprtc-source", (src) => {
      assert.equal(src, paths.hiprtcSource);
      return { source: src, revision: "5b591b2ff64aac4c1c08be879b0d5f89fd713d50" };
    }),
    buildHiprtc: stage("hiprtc-build", (cfg, env) => {
      assert.equal(cfg.output, paths.hiprtc);
      assert.equal(env?.["MOM_BUILD_JOBS"], "2");
      write(path.join(cfg.output, "result.json"), "hiprtc\n");
      return { version: 1, role: "windows-hiprtc-static-host" };
    }),
    cudartCatalog: stage("cudart-catalog", () => {
      return { archive: { fileName: "fixture.zip", bytes: archiveBytes.length, sha256: archiveSha256, url: "https://example.invalid/fixture.zip" }};
    }),
    downloadCudart: stage("cudart-download", (out) => write(out, archiveBytes)),
    prepareCudart: stage("cudart-prepare", (archive, out) => {
      assert.equal(fileHash(archive), archiveSha256);
      write(path.join(out, "runtime/cudart_static.lib"), "cudart");
    }),
    readCudart: stage("cudart-read", (out) => {
      return { cudartStatic: path.join(out, "runtime/cudart_static.lib"), receipt: { source: { archivePath: paths.archive, sha256: archiveSha256 }}};
    }),
    amdhipCatalog: () => ({ library: { fileName: "amdhip64.lib" }}),
    prepareAmdhip: stage("amdhip-prepare", async (val) => {
      assert.match(val.localBuildId, /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i);
      assert.notEqual(val.localBuildId, localBuildId);
      amdhipBuildId = val.localBuildId;
      write(path.join(val.output, "amdhip64.lib"), "amdhip");
      return { localBuildId: amdhipBuildId };
    }),
    readAmdhip: stage("amdhip-read", (out) => ({ amdhip64: path.join(out, "amdhip64.lib"), receipt: { localBuildId: amdhipBuildId }})),
    buildAcpp: stage("acpp-build", (cfg, env) => {
      assert.equal(cfg.jobs, 2);
      assert.equal(env?.["MOM_AOT_BUILD_ONLY"], "1");
      write(path.join(cfg.output, "result.json"), "acpp\n");
      return { version: 1, role: "windows-acpp-static-host" };
    }),
    exportComponent: stage("export", (val, env) => {
      assert.equal(val.output, paths.component);
      assert.equal(env?.["MOM_BUILD_JOBS"], "2");
      write(path.join(val.output, "component.json"), "component\n");
    }),
    verifyProducers: stage("verify-producers", (val) => {
      assert.equal(val.llvmOutput, targetLlvm.output);
      return { provenance: { localBuildId }, llvm: { admission: { generationId }}};
    }),
    matchComponent: stage("match-component", (root) => { assert.equal(root, paths.component); return component; }),
    readComponent: stage("read-component", (root) => { assert.equal(root, paths.component); return component; }),
  };
  return { workspace, input, dependencies, calls, paths, get amdhipBuildId() { return amdhipBuildId; } };
}

const componentTest = fixtureTests({}, fixture_3);

describe("Local Windows host-component coordinator", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("checks the active scope before inspecting inputs", () =>
    assertScopeFirst(deps => buildLocalNativeWindowsHostComponent(null, deps)));

  componentTest("builds the producer sequence with jobs=2 and warm-readmits without rerunning producers", async f => {
    const first = await buildLocalNativeWindowsHostComponent(f.input, f.dependencies);
    assert.deepEqual(f.calls.filter(name => producerStageNames.includes(name)), producerStageNames);
    assertFields(first, { workspace: f.workspace, componentRoot: f.paths.component });
    assert.deepEqual([ first.jobs, first.reused, first.buildOnly, first.compiled, first.executed, first.publicationQualified ],
      [ 2, false, true, true, false, false ]);
    assert.equal(Object.hasOwn(first, "runAttempt"), false);
    assert.match(f.amdhipBuildId || "", /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i);
    assert.deepEqual(fs.readdirSync(f.paths.root).sort(), [
      "acpp", "amdhip", "archives", "comgr", "component", "cudart",
      "hiprtc", "hiprtc-config.json", "hiprtc-source", "resources", "resources-config.json",
    ]);
    assert.equal(readJson(f.paths.resourcesConfig).target, "win32");
    assert.equal(readJson(f.paths.hiprtcConfig).source, f.paths.hiprtcSource);

    const before = f.calls.length, second = await buildLocalNativeWindowsHostComponent(f.input, f.dependencies),
      later = f.calls.slice(before);
    assertFields(second, { componentRoot: first.componentRoot, reused: true });
    for (const check of [ "verify-producers", "match-component", "read-component" ]) { assert.ok(later.includes(check)); }
    assert.deepEqual(later.filter(name => producerStageNames.includes(name)), []);
    assert.equal(fs.readFileSync(path.join(f.paths.component, "component.json"), "utf8"), "component\n");
  });

  componentTest("rejects a different AMDHIP build identity on the final runtime read", async f => {
    const { readAmdhip } = f.dependencies;
    f.dependencies.readAmdhip = root => {
      const inputs = readAmdhip(root);
      if (f.calls.includes("read-component")) { inputs.receipt.localBuildId = localBuildId; }
      return inputs;
    };
    await assert.rejects(buildLocalNativeWindowsHostComponent(f.input, f.dependencies), /runtime changed/);
  });

  componentTest("rejects device receipt drift during component admission", async f => {
    const { readComponent } = f.dependencies;
    f.dependencies.readComponent = root => {
      fs.writeFileSync(path.join(f.paths.resources, "result.json"), "changed\n");
      return readComponent(root);
    };
    await assert.rejects(buildLocalNativeWindowsHostComponent(f.input, f.dependencies), /resource receipt changed/);
  });

  componentTest("rejects a cached CUDA archive replaced while matching the component", async f => {
    const { matchComponent } = f.dependencies;
    await buildLocalNativeWindowsHostComponent(f.input, f.dependencies);
    f.dependencies.matchComponent = root => {
      const replacement = f.paths.archive + ".new";
      fs.copyFileSync(f.paths.archive, replacement);
      fs.renameSync(replacement, f.paths.archive);
      return matchComponent(root);
    };
    await assert.rejects(buildLocalNativeWindowsHostComponent(f.input, f.dependencies), /archive changed/);
  });

  componentTest("rejects LLVM drift during production and preserves unknown, partial or stale managed state", async (drifted, t) => {
    const origLlvm = drifted.dependencies.buildWindowsLlvm;
    let llvmCalls = 0;
    drifted.dependencies.buildWindowsLlvm = (...args) => {
      const res = origLlvm(...args);
      if (++llvmCalls === 2) { res.admission.admission.generationId = "22222222-2222-4222-8222-222222222222"; }
      return res;
    };
    await assert.rejects(buildLocalNativeWindowsHostComponent(drifted.input, drifted.dependencies), /inputs changed during production/);

    const unknown = fixture_3(t), extra = write(path.join(unknown.paths.root, "operator-data"), "preserve");
    await assert.rejects(buildLocalNativeWindowsHostComponent(unknown.input, unknown.dependencies), /unknown entries/);
    assert.equal(fs.readFileSync(extra, "utf8"), "preserve");
    assert.deepEqual(unknown.calls, [ "scope", "tools", "cudart-catalog" ]);

    const partial = fixture_3(t);
    mkdir(partial.paths.resources);
    await assert.rejects(buildLocalNativeWindowsHostComponent(partial.input, partial.dependencies), /incomplete or contains unknown entries/);
    assert.deepEqual(fs.readdirSync(partial.paths.root), [ "resources" ]);
    assert.deepEqual(partial.calls, [ "scope", "tools", "cudart-catalog" ]);

    const stale = fixture_3(t);
    await buildLocalNativeWindowsHostComponent(stale.input, stale.dependencies);
    fs.appendFileSync(stale.paths.resourcesConfig, "stale\n");
    await assert.rejects(buildLocalNativeWindowsHostComponent(stale.input, stale.dependencies), /resource config is stale/);
    assert.ok(fs.readFileSync(stale.paths.resourcesConfig, "utf8").endsWith("stale\n"));
    assert.equal(fs.existsSync(path.join(stale.paths.component, "component.json")), true);
  });
});
