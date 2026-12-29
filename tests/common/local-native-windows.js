"use strict";

// Inert inputs only. Each coordinator supplies its own producer behavior and checks.
const assert = require("node:assert/strict"), { spawnSync } = require("node:child_process"),
  fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const { fileHash, scriptIdentity, sourceInputs } = require("../../scripts/build-source-inputs");
const local = require("../../scripts/build-local-native-sdk");
const { expectRun } = require("./cpp-source");
const { mkdir, plainTempDir, repo, sha256: sha, tempDir, writeArchive, writeFile, writeFile: write,
  writeJson } = require("./fs-fixture");
const localBuildId = "12345678-1234-4234-9234-123456789abc";

function workspaceFixture(t, stage) {
  const base = plainTempDir(t, "mom-local-windows-" + stage + "-");
  const workspace = local.admitWorkspace(path.join(base, "workspace"), fs.realpathSync(repo));
  return { base, workspace, support: local.supportPaths(workspace) };
}

function toolsFixture(root = "/fixture", compiler = root) {
  return {
    git: path.join(root, "git"), cmake: path.join(root, "cmake"), ninja: path.join(root, "ninja"),
    cc: path.join(compiler, "icx"), cxx: path.join(compiler, "icpx"), systemdRun: path.join(root, "systemd-run"),
  };
}

function hostSdk(workspace, result, descriptor, files, overlay) {
  return {
    root: path.join(workspace, "windows-host-sdk/sdk"),
    pins: {
      resultSha256: result.repeat(64), descriptorSha256: descriptor.repeat(64),
      filesSha256: files.repeat(64), overlaySha256: overlay.repeat(64),
    },
  };
}

function coordinator(tools) {
  const calls = [];
  function record(name, ...args) { calls.push({ name, args }); }
  // A CI job's own MOM_BUILD_JOBS must not leak into the default.
  const dependencies = {
    environment: { MOM_BUILD_JOBS: "2" },
    verifyScope() { record("scope"); },
    resolveTools() { record("tools"); return tools; },
  };
  return { calls, record, dependencies };
}

function assertScopeFirst(invoke, message = "scope missing") {
  const calls = [];
  const deps = {
    verifyScope() { calls.push("scope"); throw new Error(message); },
    resolveTools() { calls.push("tools"); return {}; },
    validateTools() { calls.push("tools"); },
  };
  const verify = () => assert.deepEqual(calls, [ "scope" ]);
  const result = (() => {
    try { return invoke(deps); } catch (error) {
      assert.match(String(error), new RegExp(message));
      verify();
      return null;
    }
  })();
  if (result && typeof result.then === "function") {
    return assert.rejects(result, new RegExp(message)).then(verify);
  }
  assert.equal(result, null, "expected scope check to fail before inspecting inputs");
  return undefined;
}

function fakeLocalTools(root, { symlinkIcx = false } = {}) {
  const bin = path.join(root, "tools"); fs.mkdirSync(bin, { recursive: true });
  const cxx = path.join(bin, "icpx");
  if (symlinkIcx) {
    const actualCxx = path.join(bin, "icx-real");
    fs.writeFileSync(actualCxx, "fixture compiler\n"); fs.symlinkSync(actualCxx, cxx);
  }
  return {
    git: path.join(bin, "git"), systemdRun: "/usr/bin/systemd-run",
    cmake: path.join(bin, "cmake"), ninja: path.join(bin, "ninja"),
    cc: path.join(bin, "icx"), cxx,
  };
}

function localFixture(t, context) {
  const root = plainTempDir(t, "mom-local-sdk-"), workspace = path.join(root, "native-sdk");
  local.admitWorkspace(workspace, fs.realpathSync(repo));
  return { root, workspace, context: context(workspace) };
}

function compilerTools(root) {
  const bin = mkdir(path.join(root, "tools"));
  const tool = name => write(path.join(bin, name), "fixture\n", { flag: "wx", mode: 0o755 });
  return { git: tool("git"), cmake: tool("cmake"), ninja: tool("ninja"), cc: tool("icx"), cxx: tool("icpx") };
}

/** Assert both ways of launching a local SDK slice. For an enclosing scope, supply just
 * the kernel files so the real scope validator and the child launcher both run. */
function scopedLaunch(t, enclosed, systemdRun, label, script, args) {
  const environment = { ...process.env, MOM_BUILD_JOBS: "2", MOM_LOCAL_NATIVE_SCOPE: enclosed ? "1" : "" },
    file = path.resolve(repo, "scripts", script), calls = [];
  if (enclosed) {
    const read = fs.readFileSync;
    t.mock.method(fs, "readFileSync", (name, ...options) => {
      switch (name) {
        case "/proc/self/cgroup": return "0::/test.scope\n";
        case "/proc/self/mountinfo": return "31 22 0:30 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
        case "/sys/fs/cgroup/test.scope/memory.max": calls.push("memory"); return String(4 * 1024 ** 3);
        case "/sys/fs/cgroup/test.scope/memory.swap.max": calls.push("swap"); return "0";
        default: return Reflect.apply(read, fs, [ name, ...options ]);
      }
    });
  }
  const run = (command, argv, options) => {
    assert.equal(options.env["MOM_AOT_BUILD_ONLY"], "1");
    assert.equal(options.env["MOM_BUILD_JOBS"], "2");
    assert.ok(!Object.hasOwn(options, "timeout"));
    const child = options.label === label ? [ file, ...args ] : [ file, "--memory-probe" ];
    if (enclosed) {
      assert.equal(options.env["MOM_LOCAL_NATIVE_SCOPE"], "1");
      assert.equal(command, process.execPath);
      assert.deepEqual(argv, child);
    } else {
      assert.equal(command, systemdRun);
      assert.deepEqual(argv, [ "--user", "--scope", "--quiet", "--property=MemoryMax=" + 4 * 1024 ** 3,
        "--property=MemorySwapMax=0", "--", process.execPath, ...child ]);
    }
    calls.push(options.label);
    return { pid: 1, output: [], stdout: Buffer.alloc(0), stderr: Buffer.alloc(0), status: 0, signal: null };
  };
  const proof = enclosed ? [ "memory", "swap" ] : [];
  return { run, environment, verify: () => assert.deepEqual(calls, [ ...proof, "systemd memory-limit preflight", ...proof, label ]) };
}

function fakeSupportTools(base) {
  const bin = path.dirname(base.git), tool = name => path.join(bin, name);
  return {
    hermes: { git: base.git, cmake: base.cmake, cc: base.cc, cxx: base.cxx, ninja: base.ninja },
    cmake: base.cmake, ninja: base.ninja,
    openssl: { ar: tool("ar"), cc: base.cc, make: tool("make"), perl: tool("perl"), ranlib: tool("ranlib"), tar: tool("tar") },
    zstd: { ar: tool("ar"), cc: base.cc, make: tool("make"), mkdir: tool("mkdir"), tar: tool("tar") },
    openmp: { cc: base.cc, cmake: base.cmake, cxx: base.cxx, ninja: base.ninja, readelf: tool("readelf"), tar: tool("tar") },
  };
}

function controllerSupport(io, hermes, ioHash, hermesHash = ioHash) {
  const pin = (kind, root, handoffSha256) => ({ root, handoffSha256, admitted: { kind, localBuildId }});
  return { localBuildId, io: pin("io", io, ioHash), hermes: pin("hermes", hermes, hermesHash) };
}

function windowsLlvmFixture(workspace, descriptor, reused = false) {
  const { localWindowsLlvmSdkPaths } = require("../../scripts/build-local-native-windows-sdk");
  const paths = localWindowsLlvmSdkPaths(workspace);
  mkdir(paths.output);
  if (!fs.existsSync(paths.descriptor)) { writeJson(paths.descriptor, descriptor); }
  if (!fs.existsSync(paths.provenance)) { writeJson(paths.provenance, { localBuildId }); }
  return {
    workspace, ...paths, descriptorSha256: fileHash(paths.descriptor), provenanceSha256: fileHash(paths.provenance),
    admission: { admission: { generationId: "11111111-2222-4333-8444-555555555555" }},
    jobs: 2, buildOnly: true, compiled: true, executed: false, publicationQualified: false, reused,
  };
}

function traceStages(calls) {
  return (name, run) => (...args) => {
    calls.push(name);
    return run(...args);
  };
}

const windowsSdkIncludeSubdirs = [
  "msvc/include", "sdk/include/ucrt", "sdk/include/shared", "sdk/include/um", "sdk/include/winrt",
];
const windowsSdkIncludeRoots = windowsSdkIncludeSubdirs.map(name => "/mom-sdk/" + name);

function windowsControllerConfig(root = "/sdk fixture/with spaces") {
  const at = name => path.join(root, name);
  return {
    version: 1,
    tools: {
      clangCl: at("clang-cl"), lldLink: at("lld-link"), shermaot: at("shermes"), llvmNm: at("llvm-nm"),
      llvmReadobj: at("llvm-readobj"), llvmObjdump: at("llvm-objdump"), clangResourceInclude: at("clang/include"),
    },
    hermes: { source: at("hermes-source"), build: at("hermes-build"), shermaot: at("shermes") },
    windowsSdk: {
      overlay: at("vfs overlay.json"), sourceRoot: at("windows sdk"),
      includeRoots: [ ...windowsSdkIncludeSubdirs.map(at), at("exact/include") ],
      libraryRoots: [ at("msvc/lib"), at("sdk/lib/ucrt"), at("sdk/lib/um") ],
      msvcLibraries: [ at("msvc/lib/libcmt.lib"), at("msvc/lib/libcpmt.lib"), at("msvc/lib/oldnames.lib") ],
      ucrtLibraries: [ at("msvc/lib/libvcruntime.lib"), at("msvc/lib/libucrt.lib") ],
      importLibraries: [ at("sdk/lib/um/kernel32.lib"), at("sdk/lib/um/WS2_32.lib") ],
      allowedImports: [ "KERNEL32.dll", "WS2_32.dll" ],
    },
    libraries: {
      sourceInclude: at("openssl-source/include"), ssl: at("windows-openssl/libssl.a"),
      crypto: at("windows-openssl/libcrypto.a"), libuv: at("libuv.lib"), zlib: at("zlibstatic.lib"),
    },
  };
}

function windowsLlvmDescriptor(root = "/sdk fixture/with spaces") {
  const full = windowsControllerConfig(root);
  const { clangCl, lldLink, llvmNm, clangResourceInclude } = full.tools;
  const { overlay, sourceRoot, includeRoots, libraryRoots, msvcLibraries, ucrtLibraries, importLibraries } = full.windowsSdk;
  return {
    version: full.version,
    tools: { clangCl, lldLink, llvmNm, clangResourceInclude },
    windowsSdk: { overlay, sourceRoot, includeRoots, libraryRoots, msvcLibraries, ucrtLibraries, importLibraries },
  };
}

function windowsGpuDescriptor(profile = "oneapi", cuda = profile === "dpcpp" || profile === "acpp-cuda", root = "/sdk fixture/oneapi") {
  const at = name => path.join(root, name);
  const config = {
    version: 1,
    profile,
    tools: {
      clang: at("bin/clang++"), clangC: at("bin/clang"),
      llvmNm: at("bin/llvm-nm"), llvmReadobj: at("bin/llvm-readobj"), llvmObjcopy: at("bin/llvm-objcopy"),
    },
    includeRoots: [ at("include/clang"), at("include/sycl") ],
    overlay: at("windows/vfs-overlay.json"),
  };
  if (cuda) { config.cuda = { sdk: at("cuda"), nvrtcInclude: at("cuda/include"), headers: at("cuda/nvrtc-headers.inc") }; }
  if (profile.startsWith("acpp-")) {
    config.acpp = { source: at("source"), generatedInclude: at("generated/include"), plugin: at("bin/acpp-clang") };
  }
  return config;
}

function windowsSdkOverlayFixture(root, includeRoots = windowsSdkIncludeRoots) {
  const sdkRoot = path.join(root, "sdk"), overlayPath = path.join(root, "vfs-overlay.json");
  const files = new Map(), roots = [];
  for (const [ index, virtual ] of includeRoots.entries()) {
    const relative = (windowsSdkIncludeSubdirs[index] || `sdk/include/extra-${index}`) + "/fixture.h";
    const physical = writeFile(path.join(sdkRoot, ...relative.split("/")), "#pragma once\n", { flag: "wx" });
    roots.push({ type: "file", name: virtual + "/fixture.h", "external-contents": physical });
    files.set(relative.toLowerCase(), { path: relative, sha256: fileHash(physical), bytes: fs.statSync(physical).size });
  }
  writeJson(overlayPath, { "case-sensitive": false, roots });
  const pins = {
    resultSha256: "1".repeat(64), descriptorSha256: "2".repeat(64),
    filesSha256: "3".repeat(64), overlaySha256: fileHash(overlayPath),
  };
  const sdk = {
    sourceRoot: sdkRoot, overlay: overlayPath,
    includeRoots: [ ...includeRoots ], libraryRoots: [ path.join(sdkRoot, "msvc/lib") ],
  };
  return { root, sdkRoot, overlayPath, files, pins, sdk, admitted: { root, sdkRoot, overlayPath, pins, sdk, files }};
}

function windowsHostComponentFixture(root) {
  const { archiveSha256 } = require("../../scripts/build-native-windows-llvm-sdk");
  const { revision: comgrRevision, hostSources } = require("../../scripts/build-native-windows-comgr-sdk");
  const { clrRevision, sourceFiles: hiprtcSourceFiles } = require("../../scripts/build-native-windows-hiprtc-sdk");
  const acppRevision = "da2463e45aa90aa36306c45abcfc05b87de51bc6";
  const generationId = "123e4567-e89b-42d3-a456-426614174000";
  const groups = { acpp: 9, hiprtc: 1, comgr: 1, llvm: 164 };
  const link = {}, files = {};
  fs.mkdirSync(root, { recursive: true });
  for (const [ group, count ] of Object.entries(groups)) {
    link[group] = [];
    for (let index = 0; index < count; index++) {
      const stem = String(index).padStart(3, "0");
      const basename = group === "hiprtc" ? "hiprtc-host-intel.lib"
        : group === "comgr" ? "amd_comgr.lib" : `${group}-${stem}.lib`;
      const relative = `lib/${group}/${stem}-${basename}`;
      const file = writeArchive(path.join(root, relative));
      link[group].push(relative);
      files[relative] = { sha256: fileHash(file), bytes: fs.statSync(file).size };
    }
  }
  const runtimeInputs = {};
  for (const [ name, basename ] of Object.entries({ cudartStatic: "cudart_static.lib", amdhip64: "amdhip64.lib" })) {
    const relative = "runtime/" + basename, file = writeArchive(path.join(root, relative));
    const proof = { path: relative, bytes: fs.statSync(file).size, sha256: fileHash(file) };
    runtimeInputs[name] = proof;
    files[relative] = { sha256: proof.sha256, bytes: proof.bytes };
  }
  const comgrArchiveSha256 = files[link["comgr"][0]]?.sha256 || "e".repeat(64);
  const comgrReceiptSha256 = "d".repeat(64), resourceReceiptSha256 = "2".repeat(64);
  const manifest = {
    version: 3, kind: "windows-native-host-sdk",
    pins: {
      version: 3, targetTriple: "x86_64-pc-windows-msvc", linkOrder: [ "acpp", "hiprtc", "comgr", "llvm" ],
      llvm: { sourceArchiveSha256: archiveSha256, archives: 164 },
      comgr: { sourceRevision: comgrRevision, archives: 1, objects: hostSources.length },
      acpp: { sourceRevision: acppRevision, archives: 9 },
      hiprtc: {
        sourceRevision: clrRevision, comgrRevision, archiveName: "hiprtc-host-intel.lib",
        archives: 1, objects: hiprtcSourceFiles.length + 1,
      },
    },
    link, runtimeInputs, files,
    provenance: {
      llvm: { generationId, receiptSha256: "a".repeat(64), admissionSha256: "b".repeat(64), objectProofSha256: "c".repeat(64) },
      comgr: { receiptSha256: comgrReceiptSha256, archiveSha256: comgrArchiveSha256, llvmGenerationId: generationId },
      acpp: { receiptSha256: "f".repeat(64), sourceRevision: acppRevision, llvmGenerationId: generationId, rocmResourceReceiptSha256: resourceReceiptSha256 },
      hiprtc: {
        receiptSha256: "1".repeat(64), archiveSha256: files[link["hiprtc"][0]]?.sha256 || "e".repeat(64),
        sourceRevision: clrRevision, comgrRevision, comgrReceiptSha256, comgrArchiveSha256, resourceReceiptSha256,
        archiveMembers: [ ...hiprtcSourceFiles.map(name => path.basename(name, ".cpp") + ".obj"), "hipRTC_header.obj" ],
      },
    },
    buildOnly: true, publicationQualified: false,
  };
  writeJson(path.join(root, "component.json"), manifest, true);
  return manifest;
}

function psQuote(value) { return "'" + value.replaceAll("'", "''") + "'"; }

function runPowerShell(driver, args = [], options = {}) {
  const result = spawnSync("powershell.exe", [
    "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", driver, ...args,
  ], { encoding: "utf8", windowsHide: true, timeout: 30000, ...options });
  assert.equal(result.error, undefined, result.error?.message || result.stdout + result.stderr);
  return result;
}

function runPowerShellOk(driver, args = [], options = {}) {
  const result = runPowerShell(driver, args, options);
  assert.equal(result.status, 0, result.stdout + result.stderr);
  return result.stdout;
}

function extractBlock(file, startMarker, endMarker, label) {
  const source = fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n");
  const start = source.indexOf(startMarker);
  const end = source.indexOf(endMarker, start);
  assert(start >= 0 && end > start, label || `Missing block ${startMarker}`);
  return source.slice(start, end);
}

// Both full and minimal descriptors must correctly quote a CMake bracket delimiter in a path.
function sdkFixture(t, prefix) {
  const root = tempDir(t, prefix), at = name => path.join(root, name);
  const descriptor = windowsControllerConfig(root), minimal = windowsLlvmDescriptor(root);
  const include = at("sdk]==]bracket/include"), header = path.join(include, "windows.h");
  descriptor.windowsSdk.includeRoots = [ include ];
  minimal.windowsSdk.includeRoots = [ include ];
  writeJson(descriptor.windowsSdk.overlay, {
    version: 0, "case-sensitive": false, roots: [{ type: "file", name: header, "external-contents": header }],
  });
  return { root, at, descriptor, minimal, header };
}

function assertCrossPlan(f, plan, extraScripts = {}) {
  assert.equal(plan.targetTriple, "x86_64-pc-windows-msvc");
  for (const lang of [ "C", "CXX" ]) {
    assert.equal(plan.compilerTools[`CMAKE_${lang}_COMPILER`], f.descriptor.tools.clangCl);
  }
  const probe = spawnSync("cmake", [ "--version" ], { encoding: "utf8" });
  if (probe.error || probe.status !== 0) { return; }
  for (const [ name, content ] of Object.entries({ toolchain: plan.toolchain, ...extraScripts })) {
    expectRun("cmake", [ "-P", writeFile(f.at(name + "-test.cmake"), content) ]);
  }
}

function writeCodeModel(source, build, targets) {
  const reply = path.join(build, ".cmake/api/v1/reply");
  writeJson(path.join(reply, "index-test.json"), { reply: { "codemodel-v2": { jsonFile: "codemodel.json" }}});
  writeJson(path.join(reply, "codemodel.json"), { paths: { source, build }, configurations: [{ targets }]});
}

function writeCompilerIds(build, cmake, version) {
  const files = {};
  for (const lang of [ "C", "CXX" ]) {
    const key = `CMAKE_${lang}_COMPILER`, file = path.join(build, `CMakeFiles/${cmake}/CMake${lang}Compiler.cmake`);
    files[lang] = writeFile(file, `set(${key}_ID "IntelLLVM")\n` + (version ? `set(${key}_VERSION "${version}")\n` : ""));
  }
  return files;
}

function cacheText(values) {
  const settings = {
    ...values, CMAKE_MSVC_RUNTIME_LIBRARY: "MultiThreaded", CMAKE_C_COMPILER_TARGET: "x86_64-pc-windows-msvc",
    CMAKE_CXX_COMPILER_TARGET: "x86_64-pc-windows-msvc", CMAKE_INCLUDE_SYSTEM_FLAG_C: "/external:I",
    CMAKE_INCLUDE_SYSTEM_FLAG_CXX: "/external:I",
  };
  return Object.entries(settings).map(([ k, v ]) => `${k}:STRING=${v}\n`).join("");
}

const required = [ "ur_loader", "ur_common", "cuda", "ur_adapter_level_zero", "level-zero-v2", "ur_adapter_opencl",
  "level_zero_utils", "umf", "umf_ba", "umf_coarse", "umf_utils", "hwloc", "OpenCL" ];

/** Structural COFF payload only; these fixtures cannot qualify a compiler or miner. */
function coffObject() {
  const b = Buffer.alloc(61); b.writeUInt16LE(0x8664); b.writeUInt16LE(1, 2); b.write(".text", 20); b.writeUInt32LE(1, 36);
  b.writeUInt32LE(60, 40); b.writeUInt32LE(0x60000020, 56); b[60] = 0xc3; return b;
}

/** One tiny complete component for transport and full-application admission tests. */
function fixture(t) {
  const { stageWindowsDpcppComponent } = require("../../scripts/native-windows-dpcpp-component");
  const root = plainTempDir(t, "mom-windows-component-", fs.realpathSync(os.tmpdir()));
  const input = path.join(root, "input"), output = path.join(root, "installed");
  const library = name => writeArchive(path.join(input, name + ".lib"));
  const objects = [ "drivers.obj", "driver-aliases.obj" ].map(name => writeFile(path.join(input, name), coffObject()));
  const links = { libraries: required.map(library), wholeArchives: [ "mom-sycl-static", "ze_loader" ].map(library), objects };
  const produce = () => stageWindowsDpcppComponent(links, { path: "/original/receipt.json", sha256: "1".repeat(64) }, output);
  const edit = (change) => { const p = path.join(output, "component.json"), r = JSON.parse(fs.readFileSync(p, "utf8")); change(r); fs.writeFileSync(p, JSON.stringify(r)); };
  return { root, input, output, links, produce, edit };
}

/** Tiny admitted-shape vendor SDK for reader/application tests; no vendor bytes or claims of qualification. */
function vendorNvrtcFixture(parent) {
  const recipeFiles = require("../../scripts/prepare-native-nvrtc-sdk").nvrtcSdkRecipe().graph,
    root = path.join(parent, "vendor-nvrtc"), originals = path.join(parent, "nvrtc-originals");
  const outputs = {}, files = {};
  fs.mkdirSync(path.join(root, "lib/x64"), { recursive: true }); fs.mkdirSync(path.join(root, "include"));
  fs.mkdirSync(path.join(root, "licenses/nvrtc"), { recursive: true }); fs.mkdirSync(path.join(root, "licenses/nvptxcompiler")); fs.mkdirSync(originals);
  const members = [ "include/nvrtc.h", "include/nvPTXCompiler.h", "lib/x64/nvrtc_static.lib", "lib/x64/nvrtc-builtins_static.lib",
    "lib/x64/nvptxcompiler_static.lib", "licenses/nvrtc/LICENSE", "licenses/nvptxcompiler/LICENSE" ];
  for (const member of members) {
    const file = path.join(root, ...member.split("/")), data = member.endsWith(".lib") ? "!<arch>\n" : "fixture " + member + "\n";
    fs.writeFileSync(file, data);
    const archive = member.includes("nvptxcompiler") ? "nvptxcompiler" : "nvrtc";
    outputs[member] = { kind: "file", bytes: fs.statSync(file).size, sha256: fileHash(file), source: { archive, member }};
    files[file] = outputs[member].sha256;
  }
  const archives = {};
  for (const name of [ "nvrtc", "nvptxcompiler" ]) {
    const file = path.join(originals, name + ".zip"); fs.writeFileSync(file, "fixture archive " + name);
    archives[name] = { path: file, url: "https://vendor.invalid/" + name + ".zip", sha256: fileHash(file), bytes: fs.statSync(file).size };
    files[file] = archives[name]?.sha256 || "";
  }
  const sourceReceipt = path.join(originals, "fetch.json"), tool = path.join(originals, "unzip");
  fs.writeFileSync(sourceReceipt, JSON.stringify({ archives })); fs.writeFileSync(tool, "fixture unzip tool");
  files[sourceReceipt] = fileHash(sourceReceipt); files[tool] = fileHash(tool);
  const receipt = { version: 1, target: "nvrtc-sdk-windows", platform: "windows", vendorVersion: "13.1.115",
    status: "PASS", networked: false, buildOnly: true, compiled: false, sourceRebuilt: false, vendorPrebuilt: true,
    publicationQualified: false, redistributionQualified: false, producerSha256: "a".repeat(64), recipe: { sha256: "b".repeat(64), files: recipeFiles },
    tool: { path: tool, sha256: fileHash(tool), version: "fixture unzip" },
    source: { directory: originals, receipt: { version: 1, target: "nvrtc-windows", status: "PASS", networked: true, buildOnly: true, compiled: false,
      publicationQualified: false, fetcherSha256: "c".repeat(64), recipe: { sha256: "d".repeat(64), files: {}}, archives },
    receiptSha256: fileHash(sourceReceipt) }, output: root, files: outputs };
  const receiptFile = path.join(root, "sdk.json"); fs.writeFileSync(receiptFile, JSON.stringify(receipt));
  const receiptSha256 = fileHash(receiptFile); files[receiptFile] = receiptSha256;
  for (const relative of Object.keys(recipeFiles)) { const file = path.resolve(repo, ...relative.split("/")); files[file] = fileHash(file); }
  return { root, libraries: members.filter(member => member.startsWith("lib/x64/")).map(member => path.join(root, ...member.split("/"))),
    receipt, receiptFile, receiptSha256, files };
}

// Inventories use sorted slash-separated paths on both Windows and Linux.
function handoffFiles(root, files) {
  return files.map(file => ({
    path: path.relative(root, file).split(path.sep).join("/"), bytes: fs.statSync(file).size, sha256: fileHash(file),
  })).sort((a, b) => a.path < b.path ? -1 : a.path > b.path ? 1 : 0);
}

// Each caller supplies a fresh LLVM descriptor for the matching Hermes Intel runtime.
function controllerHandoffs({ llvmDescriptor, ioRoot, hermesRoot, compiler, allowedImports }) {
  const pin = "a".repeat(64), io = file => path.join(ioRoot, file), ioInclude = io("io-sdk/include"),
    hermes = file => path.join(hermesRoot, file), libRoot = hermes("intel-runtime/lib"),
    libraries = Object.fromEntries([ "libircmt.lib", "libirc.lib", "libmmt.lib", "svml_dispmt.lib", "libdecimal.lib" ]
      .map(name => [ name, path.join(libRoot, name) ]));
  llvmDescriptor.windowsSdk.libraryRoots.push(libRoot);
  llvmDescriptor.windowsSdk.msvcLibraries.push(...Object.values(libraries));
  return {
    llvmDescriptor,
    io: { kind: "io", handoff: io("handoff.json"), handoffSha256: pin, files: {},
      libraries: { sourceInclude: io("openssl-sdk/include"), ssl: io("openssl-sdk/lib/libssl.lib"),
        crypto: io("openssl-sdk/lib/libcrypto.lib"), libuv: io("io-sdk/lib/uv_a.lib"),
        zlib: io("io-sdk/lib/zlibstatic.lib"), libuvInclude: ioInclude, zlibInclude: ioInclude,
        zlibGeneratedInclude: ioInclude }},
    hermes: { kind: "hermes", handoff: hermes("handoff.json"), handoffSha256: pin, files: {},
      hermes: { source: hermes("hermes/source"), build: hermes("hermes/build") },
      intelRuntime: { libRoot, libraries, licenses: { license: hermes("intel-runtime/licenses/LICENSE.rtf") }}},
    hermesAot: { artifacts: { compiler }, files: { [compiler]: pin }},
    tools: { shermaot: compiler, llvmReadobj: "/tools/llvm-readobj.exe" }, allowedImports,
  };
}

// The producer keeps insertion order. Only the handoff sorts the SDK map, which can be held stale for drift tests.
function gpuHandoff(root, graph) {
  const { profile, configFile, isolation, objects } = graph, graphFile = path.join(root, "output/result.json"),
    handoffFile = path.join(root, "handoff.json"), pin = { profile },
    handoff = { format: "mom-windows-gpu-handoff-v1", profile, files: [], sdkInputs: {},
      buildOnly: true, executed: false, publicationQualified: false },
    state = { graph, graphFile, configFile, handoffFile, objects, pin, resign };
  function resign(syncSdkMap = true) {
    writeJson(graphFile, state.graph);
    const sdk = state.graph.sdkInputs;
    if (syncSdkMap) { handoff.sdkInputs = Object.fromEntries(Object.keys(sdk).sort().map(k => [ k, sdk[k] ])); }
    handoff.files = handoffFiles(root, [ configFile, graphFile, isolation, ...objects.map(r => r.path) ]);
    writeJson(handoffFile, handoff);
    pin.receiptSha256 = fileHash(graphFile);
    pin.configSha256 = fileHash(configFile);
    pin.handoffSha256 = fileHash(handoffFile);
  }
  resign();
  return state;
}

const save = (root, name, value) => writeJson(path.join(root, name), value, true);
const winCmake = "C:\\Tools\\cmake.exe", winCc = "C:\\Tools\\icx-cl.exe", winNinja = "C:\\Tools\\ninja.exe";
const toolHashes = paths => Object.fromEntries(paths.map(file => [ file, sha(file) ]));
const supportArchive = (name, handoff) => "!<arch>\n" + (handoff ? "fixture\n" : name);

function fetchRecord(target, recipe) {
  return {
    version: 1, target, status: "PASS", networked: true, buildOnly: true, compiled: false, publicationQualified: false,
    fetcherSha256: scriptIdentity(path.join(repo, "scripts/fetch-native-sdk-sources.js")),
    recipe: { sha256: sha(JSON.stringify(recipe)), files: recipe.graph },
  };
}

function writeSupportArtifacts(root, files, omitted = []) {
  return Object.fromEntries(Object.entries(files).map(([ name, body ]) => [
    name, omitted.includes(name) ? sha(body) : fileHash(writeFile(path.join(root, name), body)),
  ]));
}

function writeIoSupport(root, provenance, { handoff = false } = {}) {
  const { ioPins, ioRecipeFiles } = require("../../scripts/build-native-io");
  const { opensslPin, opensslBuildRecipe } = require("../../scripts/build-native-openssl");
  const { ioSourceRecipe, ioArchiveUrls, buildArchiveUrls } = require("../../scripts/fetch-native-sdk-sources");
  const ioRoot = path.join(root, "io-sdk"), sslRoot = path.join(root, "openssl-sdk"),
    ioSource = handoff ? "C:\\runner\\io-source" : "C:\\native-fetch",
    sslSource = handoff ? "C:\\runner\\openssl-source" : "C:\\native-fetch",
    libuv = ioSource + "\\libuv-v1.51.0.tar.gz", zlib = ioSource + "\\zlib-1.3.1.tar.gz",
    openssl = sslSource + "\\openssl-3.5.9.tar.gz", sslRecipe = opensslBuildRecipe(),
    ioFetch = save(provenance, "io-fetch.json", {
      ...fetchRecord("io", ioSourceRecipe()),
      archives: {
        libuv: { path: libuv, url: ioArchiveUrls.libuv, sha256: ioPins.libuv.sha256, bytes: 1000 },
        zlib: { path: zlib, url: ioArchiveUrls.zlib, sha256: ioPins.zlib.sha256, bytes: 2000 },
      },
    }),
    opensslFetch = save(provenance, "openssl-fetch.json", {
      ...fetchRecord("windows-openssl", sslRecipe),
      archives: { openssl: { path: openssl, url: buildArchiveUrls.openssl, sha256: opensslPin.sha256, bytes: 3000 }},
    });
  const ioArtifacts = writeSupportArtifacts(ioRoot, {
      "include/uv.h": "uv", "include/zlib.h": "zlib", "include/zconf.h": "zconf",
      "lib/uv_a.lib": supportArchive("uv", handoff), "lib/zlibstatic.lib": supportArchive("zlib", handoff),
    }),
    ioReceipt = save(ioRoot, "result.json", {
      version: 1, target: "win32", pins: ioPins, buildOnly: true, publicationQualified: false,
      inputs: { [libuv]: ioPins.libuv.sha256, [zlib]: ioPins.zlib.sha256 },
      fingerprints: toolHashes([ winCmake, winCc, winNinja ]), recipe: sourceInputs(repo, [], ioRecipeFiles),
      artifacts: ioArtifacts,
    });
  const tools = {
      ar: handoff ? "C:\\Tools\\llvm-ar.exe" : "C:\\Tools\\lib.exe", cc: winCc,
      link: handoff ? "C:\\Tools\\lld-link.exe" : "C:\\Tools\\link.exe", make: "C:\\Tools\\nmake.exe",
      perl: "C:\\Tools\\perl.exe", rc: handoff ? "C:\\Tools\\llvm-rc.exe" : "C:\\Tools\\rc.exe",
      tar: "C:\\Windows\\System32\\tar.exe",
    },
    sslConfig = { version: 1, jobs: 2, tools },
    config = handoff ? { sha256: fileHash(save(sslRoot, "producer-tools.json", sslConfig)) }
      : { sha256: sha(JSON.stringify(sslConfig)), tools },
    sslArtifacts = writeSupportArtifacts(sslRoot, {
      "include/openssl/opensslv.h": '#define OPENSSL_VERSION_STR "3.5.9"\n', "include/openssl/ssl.h": "ssl header\n",
      "lib/libcrypto.lib": supportArchive("crypto", handoff), "lib/libssl.lib": supportArchive("ssl", handoff),
      "bin/openssl.exe": "not included\n",
    }, handoff ? [ "bin/openssl.exe" ] : []),
    license = writeFile(path.join(sslRoot, "source/LICENSE.txt"), "OpenSSL license\n"),
    sslReceipt = save(sslRoot, "result.json", {
      version: 1, platform: "win32", target: "VC-WIN64A", opensslVersion: opensslPin.version,
      sourceDateEpoch: opensslPin.sourceDateEpoch,
      archive: { path: openssl, sha256: opensslPin.sha256, bytes: 3000, members: 20 },
      source: { files: 10, bytes: 10000, sha256: sha("source tree"),
        notice: { path: "source/LICENSE.txt", sha256: fileHash(license) }},
      config,
      tools: Object.fromEntries(Object.entries(tools).map(([ k, file ]) => [ k, { path: file, sha256: sha(file) }])),
      recipe: sslRecipe, artifacts: sslArtifacts, buildOnly: true, executed: false, publicationQualified: false,
    });
  return {
    io: { root: ioRoot, receipt: ioReceipt, artifacts: ioArtifacts },
    openssl: { root: sslRoot, receipt: sslReceipt, artifacts: sslArtifacts },
    sslConfig, license, ioFetch, opensslFetch,
  };
}

function writeHermesSupport(root, provenance, gitRoot, {
  handoff = false, shareCCompiler = true, includeRootLicense = true,
} = {}) {
  const { hermesPins, hermesRecipeFiles } = require("../../scripts/build-native-hermes");
  const { sourceRecipe } = require("../../scripts/fetch-native-sdk-sources");
  const omittedSources = handoff ? [ "lib/internal.h" ] : [];
  if (!includeRootLicense) { omittedSources.push("LICENSE"); }
  const tools = { git: "C:\\Tools\\git.exe", cmake: winCmake, cc: winCc, cxx: shareCCompiler ? winCc : "C:\\Tools\\icx.exe", ninja: winNinja },
    patches = [ "runtime/hermes-host-rejections.patch", "runtime/hermes-clang-cl.patch" ],
    sources = writeSupportArtifacts(path.join(root, "source"), {
      LICENSE: "Hermes root license\n", "include/hermes.h": "hermes header\n",
      "API/jsi.h": "Hermes API\n", "public/hermes.h": "public header\n", "lib/internal.h": "unselected source\n",
    }, omittedSources),
    producer = handoff ? "C:\\agent\\hermes-sdk" : "C:\\producer\\hermes-sdk",
    build = producer + "\\build", source = producer + "\\source", artifacts = {};
  writeFile(path.join(root, "build/lib/config/config.h"), "config");
  for (const [ name, relative, body ] of [
    [ "compiler", "bin/shermes.exe", "shermes" ],
    [ "context", "external/boost/boost_1_86_0/libs/context/boost_context.lib", supportArchive("context", handoff) ],
    [ "jsi", "jsi/jsi.lib", supportArchive("jsi", handoff) ],
    [ "public", "public/hermes/Public/hermesPublic.lib", "!<arch>\npublic" ],
    [ "runtime", "lib/hermesvmlean_a.lib", supportArchive("hermes", handoff) ],
  ]) {
    const omitted = handoff && (name === "compiler" || name === "public"), file = path.join(root, "build", relative);
    artifacts[name] = {
      path: path.win32.join(build, relative), sha256: omitted ? sha(body) : fileHash(writeFile(file, body)),
      bytes: omitted ? Buffer.byteLength(body) : fs.statSync(file).size,
    };
  }
  const fingerprints = toolHashes(Object.values(tools)), recipe = sourceInputs(repo, [], hermesRecipeFiles("win32"));
  for (const name of patches) { fingerprints[path.win32.join("C:\\repo", name)] = fileHash(path.join(repo, name)); }
  const result = {
      version: 1, target: "win32", pins: hermesPins, source, build, artifacts,
      fingerprints, sources, recipe, buildOnly: true, publicationQualified: false,
    },
    receipt = save(root, "result.json", result),
    before = save(root, "before.json", {
      pins: hermesPins, recipe, fingerprints, sources,
      configure: [ winCmake, "-DCMAKE_C_COMPILER:FILEPATH=" + winCc.replaceAll("\\", "/"),
        "-DCMAKE_CXX_COMPILER:FILEPATH=" + tools.cxx.replaceAll("\\", "/"),
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=" + winNinja.replaceAll("\\", "/") ],
      compile: [ winCmake, "--build", build, "--parallel", "2" ],
    }),
    hermesFetch = save(provenance, "hermes-fetch.json", {
      ...fetchRecord("hermes", sourceRecipe("hermes")), ...(handoff ? { archives: {}} : {}),
      git: { path: "/usr/bin/git", sha256: sha("git") },
      components: { hermes: { origin: "https://github.com/facebook/hermes.git", revision: hermesPins.revision,
        root: gitRoot, gitDirectory: "bare", shallow: true, partialClone: false }},
    }),
    hermesRoots = save(provenance, "hermes-roots.json", { hermes: gitRoot });
  return { hermes: { receipt, before, result }, tools, hermesFetch, hermesRoots };
}

function writeWindowsDeviceResourcesFixture(root, {
  revision = "27682a16360e33e37c4f3cc6adf9a620733f8fe1",
  clrRevision = "5b591b2ff64aac4c1c08be879b0d5f89fd713d50",
  bitcodeNames = [
    "asanrtl.bc", "hip.bc", "ockl.bc", "ocml.bc", "opencl.bc", "oclc_abi_version_400.bc",
    ...Array.from({ length: 65 }, (_, i) => `oclc_fixture_${i}.bc`),
  ].sort(),
  inputs,
  dependencies,
} = {}) {
  const { buildFileInputs } = require("../../scripts/build-source-inputs");
  const { writeFiles } = require("./fs-fixture");
  const source = path.join(root, "source"), install = path.join(root, "install"),
    bitcodeRoot = path.join(install, "amdgcn/bitcode");
  writeFiles(source, { "device/source.cl": "device source\n", "hiprtc/source.cpp": "HIPRTC source\n" });
  const bitcode = bitcodeNames.map(name => writeFile(path.join(bitcodeRoot, name), `verified bitcode: ${name}\n`));
  const configFile = writeFile(path.join(install, "lib/cmake/AMDDeviceLibs/AMDDeviceLibsConfig.cmake"),
    bitcodeNames.map(name => `set_property(TARGET "AMDDeviceLibs::${name.slice(0, -3)}" PROPERTY ` +
      `IMPORTED_LOCATION "\${AMD_DEVICE_LIBS_PREFIX}/amdgcn/bitcode/${name}")\n`).join(""));
  const defaultInput = inputs ? null : writeFile(path.join(root, "input.bin"), "input\n");
  const defaultDep = dependencies ? null : writeFile(path.join(root, "dependency.bin"), "dependency\n");
  const header = writeFile(path.join(root, "hipRTC"), "header\n"),
    object = writeFile(path.join(root, "hipRTC_header.obj"), "object\n");
  const receiptFile = writeJson(path.join(root, "result.json"), {
    version: 1, target: "win32", revision, clrRevision,
    recipe: { files: {}, graph: { "scripts/retained-old-recipe.js": "a".repeat(64) }},
    source: sourceInputs(source, [ "device", "hiprtc" ], []).files,
    inputs: inputs || buildFileInputs([ defaultInput ]),
    dependencies: dependencies || buildFileInputs([ defaultDep ]),
    device: buildFileInputs([ ...bitcode, configFile ]),
    header: { path: header, sha256: fileHash(header) },
    object: { path: object, sha256: fileHash(object) },
    buildOnly: true, executed: false, publicationQualified: false,
  }, true);
  return { root, source, install, bitcodeRoot, bitcode, configFile, header, object, receiptFile };
}

function assertNativeRuntimeRootGuards(baseRoot, runtimeDir, readRuntime) {
  const { mkdir } = require("./fs-fixture");
  mkdir(runtimeDir);
  const inside = writeFile(path.join(runtimeDir, "libLLVM.so.21"), "pinned runtime");
  fs.symlinkSync("missing.so", path.join(runtimeDir, "liboptional-alias.so"));
  assert.deepEqual(readRuntime(runtimeDir), [ inside ]);
  const loop = path.join(runtimeDir, "libloop.so");
  fs.symlinkSync("libloop.so", loop);
  assert.throws(() => readRuntime(runtimeDir), err => err instanceof Error && err.code === "ELOOP");
  fs.unlinkSync(loop);
  fs.symlinkSync(writeFile(path.join(baseRoot, "outside.so"), "foreign runtime"), path.join(runtimeDir, "libescape.so"));
  assert.throws(() => readRuntime(runtimeDir), /escapes its selected root/);
}


module.exports = {
  windowsSdkIncludeSubdirs, windowsSdkIncludeRoots, windowsControllerConfig, windowsLlvmDescriptor,
  windowsGpuDescriptor, windowsSdkOverlayFixture, windowsHostComponentFixture,
  psQuote, runPowerShell, runPowerShellOk, extractBlock,
  sdkFixture, assertCrossPlan, writeCodeModel, writeCompilerIds, cacheText,
  required, coffObject, fixture, vendorNvrtcFixture,
  controllerHandoffs, gpuHandoff, handoffFiles,
  save, writeIoSupport, writeHermesSupport,
  writeWindowsDeviceResourcesFixture, assertNativeRuntimeRootGuards,
  localBuildId, workspaceFixture, write, toolsFixture, hostSdk, coordinator, assertScopeFirst, fakeLocalTools,
  compilerTools, localFixture, scopedLaunch, controllerSupport, fakeSupportTools, traceStages, windowsLlvmFixture,
};
