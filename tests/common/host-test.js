"use strict";

// Source-only host tests share the Node runner, strict assertions and fixture helpers.
// Keep production builders out of registration so mocks can be installed before loading them.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { randomUUID } = require("node:crypto");
const { isDeepStrictEqual } = require("node:util");
const fixtures = require("./fs-fixture");
const policy = require("./policy-fixtures");
const { writeFiles: _writeFlatFiles, ...cppSource } = require("./cpp-source");
const { cppWarnings, expectRun, extractCppBlock, spawnOk } = cppSource;

function fixtureTest(name, create, options, run) {
  return policy.fixtureTests(run ? options : {}, create)(name, run ?? options);
}

function directoryTest(name, prefix, options, run) {
  return fixtureTest(name, t => fixtures.tempDir(t, prefix), options, run);
}

function plainDirectoryTest(name, prefix, options, run) {
  return fixtureTest(name, t => fixtures.plainTempDir(t, prefix), options, run);
}

// Unlike testCases (one named test per row), these checks run inside a single test.
// Build computed rows after setup. Failure of the factory must never count as a rejection.
function inputs(rows) {
  return typeof rows === "function" ? rows() : rows;
}

function testRows(name, rows, check, options = {}) {
  test(name, options, async t => {
    for (const row of inputs(rows)) {
      const result = check(row, t);
      if (result?.then) { await result; }
    }
  });
}

function testRejections(name, check, rows, pattern) {
  test(name, () => fixtures.assertThrowsEach(check, inputs(rows), pattern));
}

function testThrows(name, run, pattern) {
  test(name, () => assert.throws(run, pattern));
}

function testValue(name, compare, read, expected) {
  test(name, () => compare(read(), expected));
}

function regularFile(file) { return Boolean(file && fs.statSync(file, { throwIfNoEntry: false })?.isFile()); }

function discover(name, { allowBare = false } = {}) {
  const bin = process.env["MOM_TEST_LLVM_BIN"], windows = process.platform === "win32";
  const names = windows ? [ name + ".exe" ] : [ name ];
  if (windows && allowBare) { names.push(name); }
  if (bin) {
    const local = names.map(tool => path.resolve(bin, tool)).find(regularFile);
    if (local) { return local; }
  }
  const lookup = spawnSync(windows ? "where.exe" : "which", names, { encoding: "utf8", timeout: 5000 });
  if (lookup.status !== 0) { return undefined; }
  return lookup.stdout.trim().split(/\r?\n/).find(file => path.isAbsolute(file) && regularFile(file));
}

const compileFlags = [ "--target=x86_64-pc-windows-msvc", "-GS-", "-c" ];
const linkFlags = [ "/entry:mainCRTStartup", "/subsystem:console", "/nodefaultlib" ];
const unavailable = "headerless COFF LLVM toolchain unavailable; set MOM_TEST_LLVM_BIN";

function run(command, args, cwd, timeout = 120000, maxBuffer = 64 << 20) {
  return expectRun(command, args, { cwd, timeout, maxBuffer }).stdout;
}

let cachedSelectorSources;
function selectorSources() {
  if (!cachedSelectorSources) {
    cachedSelectorSources = {
      intensity: policy.read("sycl/intensity.inc"),
      internal: policy.read("sycl/lib-internal.h"),
    };
  }
  return cachedSelectorSources;
}
const selector = signature => extractCppBlock(selectorSources().intensity, signature);
const deviceHelper = signature => extractCppBlock(selectorSources().internal, signature);

function selectorDeviceHeader() {
  return `#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <type_traits>
#include ${JSON.stringify(path.join(fixtures.repo, "sycl/pow-intensity.h"))}
namespace sycl { namespace info { namespace device {
struct global_mem_size {}; struct max_compute_units {}; struct max_mem_alloc_size {}; struct vendor {}; } }
namespace ext::intel::info::device { struct gpu_eu_count_per_subslice {}; }
enum class aspect { ext_intel_gpu_eu_count_per_subslice };
struct exception {};
struct device {
  unsigned compute_units; uint64_t memory; std::string vendor_name = ""; unsigned eus_per_core = 0;
  bool cuda = false, level_zero = false, alchemist = false;
  int sm = 0;
  bool is_gpu() const { return true; }
  bool has(aspect) const { return eus_per_core != 0; }
  template <typename Info> auto get_info() const {
    if constexpr (std::is_same_v<Info, info::device::max_compute_units>) return compute_units;
    else if constexpr (std::is_same_v<Info, info::device::vendor>) return vendor_name;
    else if constexpr (std::is_same_v<Info, ext::intel::info::device::gpu_eu_count_per_subslice>)
      return eus_per_core;
    else return memory;
  }
};
}
inline bool mom_has_usm_device(const sycl::device&) { return true; }
${deviceHelper("inline bool mom_parse_env_ulong(const char* const name, unsigned long& out)")}
${selector("static unsigned parse_pow_intensity_override(const unsigned local, const char* const env_name)")}
`;
}

function runSelector(t, code, flags = [], standard = "c++20") {
  const compile = { flags: [ "-std=" + standard, "-O2", ...cppWarnings ]};
  policy.runFixture(fixtures.tempDir(t, "mom-intensity-"), "selector", selectorDeviceHeader() + code,
    { flags, compile, timeout: 10000 });
}

// Each serial bridge test can install its own callbacks. Restore even an explicitly undefined
// property, and don't leave test doubles behind if setup or an assertion throws.
function isolateHooks(names) {
  test.beforeEach(t => {
    for (const name of names) {
      const descriptor = Object.getOwnPropertyDescriptor(globalThis, name);
      t.after(() => {
        if (descriptor) { Object.defineProperty(globalThis, name, descriptor); } else { Reflect.deleteProperty(globalThis, name); }
      });
    }
  });
}

function processFixture(options) {
  const nativeProcess = require("../../runtime/process");
  return nativeProcess({ execPath: "/mom", arguments: [], platform: "linux", arch: "x64", pid: 1, ppid: 1, ...options });
}

// The serial adapter suites replace shared TCP hooks and their own native entry points for each test.
function mockSocketGlobals(extraNames, setup) {
  const names = [ "__momTCPConnect", "__momTCPWrite", "__momHandleClose", "__momTCPEnd", ...extraNames ];
  const saved = new Map();
  test.beforeEach(() => {
    for (const name of names) { saved.set(name, Object.getOwnPropertyDescriptor(globalThis, name)); }
    setup();
  });
  test.afterEach(() => {
    for (const [ name, descriptor ] of saved) {
      if (descriptor) { Object.defineProperty(globalThis, name, descriptor); } else { Reflect.deleteProperty(globalThis, name); }
    }
  });
}

// Read the fixture only after socket construction installs this client's native dispatch callback.
function testClosedWrites(socket, fixture) {
  const name = "tracks readable and writable state across end/destroy and rejects closed writes before parsing bytes";
  test(name, async () => {
    const client = socket(), { dispatch, writes, bad } = fixture();
    assert.equal(client.readable, true); assert.equal(client.writable, true);
    dispatch("end");
    assert.equal(client.readable, false); assert.equal(client.writable, false);
    let callbackError, emittedError;
    client.on("error", (error) => { emittedError = error; });
    assert.equal(client.write(bad, (error) => { callbackError = error; }), false);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(callbackError?.code, "ERR_STREAM_WRITE_AFTER_END");
    assert.equal(emittedError, callbackError);
    assert.deepEqual(writes, []);

    const destroyed = socket().destroy();
    assert.equal(destroyed.readable, false); assert.equal(destroyed.writable, false);
    let destroyedError;
    assert.equal(destroyed.write(bad, (error) => { destroyedError = error; }), false);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(destroyedError?.code, "ERR_STREAM_DESTROYED");
  });
}

// Give every negative case clean input. Failure in setup or mutation must fail the test,
// even if its message happens to match the expected admission error.
function rejectChanges(create, admit, rows) {
  for (const [ title, pattern, change, options = {} ] of rows) {
    test(title, options, t => {
      const f = create(t);
      change(f);
      assert.throws(() => admit(f), pattern);
    });
  }
}

function staticProofs(build, names) {
  const { fileHash } = require("../../scripts/build-source-inputs");
  return names.map(name => {
    const executable = fixtures.writeFile(path.join(build, name), name);
    return { executable, bytes: fs.statSync(executable).size, sha256: fileHash(executable) };
  });
}

function writeArtifacts(root, entries) {
  const { fileHash } = require("../../scripts/build-source-inputs");
  const files = fixtures.writeFiles(root, entries);
  return Object.fromEntries(Object.entries(files).map(([ name, file ]) => [ name, fileHash(file) ]));
}

function sdkReceipt(root, record) {
  const save = () => fs.writeFileSync(path.join(root, "result.json"), JSON.stringify(record));
  save();
  return { root, record, save };
}

// The COMGR and SYCL producers accept the same host overrides, with different positional SDK roots.
function compilerSelectionTests(defaultPlan, plan, configureIndex, names, cmakeCompilerPath) {
  const cc = "/opt/intel/icx", cxx = "/opt/intel/icpx";
  test(names.bootstrap, () => {
    assert.deepEqual(defaultPlan().hostCompilers, { cc: "/llvm/bin/clang", cxx: "/llvm/bin/clang++" });
    assert.ok(defaultPlan().commands[configureIndex]?.includes("-DCMAKE_CXX_COMPILER=/llvm/bin/clang++"));
  });
  test(names.pair, () => {
    const bad = [ "relative/icx", cc + ";bad", cc + "$bad", cc + "\\bad", cc + "\n" ];
    if (cmakeCompilerPath) { for (const file of bad) { assert.equal(cmakeCompilerPath(file), false, file); } }
    fixtures.assertThrowsEach(compilers => plan("/output", compilers),
      [{ cc }, { cxx }, {}, ...bad.map(file => ({ cc: file, cxx })) ], /absolute, literal pair/);
  });
  test(names.overlap, () => {
    assert.throws(() => plan("/opt/intel", { cc, cxx }), /must not enter or enclose/);
    fixtures.assertThrowsEach(plan, [ "/", path.join(fixtures.repo, "outside") ], /must not enter or enclose/);
  });
}

function usageTests(script, rows) {
  policy.testCases(rows, (_t, ...cases) => {
    for (const args of cases) { expectRun(process.execPath, [ script, ...args ], { timeout: 5000, status: 1, stderr: /Usage/, stdout: "" }); }
  });
}

const receiptNames = [ "result.json", "configured.json", "install.json", "build-complete.json" ];

// Both handoffs start from an audited SDK. Construct the producer records independently
// of the exporter and reader, including the byte counts of symlink targets.
function llvmProducer(t, prefix) {
  const root = fixtures.plainTempDir(t, prefix), admitted = path.join(root, "admitted");
  const sdkRoot = fixtures.mkdir(path.join(admitted, "sdk")), files = {};
  function addFile(name, data, mode = 0o444) {
    fixtures.writeFile(path.join(sdkRoot, name), data, { flag: "wx", mode });
    files[name] = { type: "file", bytes: Buffer.byteLength(data), sha256: fixtures.sha256(data) };
  }
  function alias(name, target) {
    fs.symlinkSync(target, path.join(sdkRoot, name));
    files[name] = { type: "symlink", target };
  }
  function audit({ archive, archiveSha256, archives, phase, configure, sourceState, sourceInputs, paths, toolIdentity, extra, pretty }) {
    const bytes = Object.values(files).reduce((sum, row) =>
      sum + (row.type === "file" ? row.bytes : Buffer.byteLength(row.target)), 0);
    const sdk = { path: sdkRoot, files: Object.keys(files).length, bytes, snapshot: { files, bytes }};
    const identity = { version: 1, role: "linux-llvm21-source-sdk", runId: randomUUID() };
    const shared = { ...identity, archiveSha256, planSha256: "a".repeat(64), configure, sourceState,
      plan: { output: admitted, prefix: sdkRoot, archive, ...paths }, ...(toolIdentity && { toolIdentity }) };
    const receipt = (name, record) => {
      const text = JSON.stringify(record, null, pretty ? 2 : undefined) + "\n";
      const file = path.join(admitted, name);
      fs.writeFileSync(file, text, { flag: "wx", mode: 0o444 });
      return { path: file, sha256: fixtures.sha256(text) };
    };
    const buildComplete = receipt("build-complete.json", { ...identity, phases: [{ name: phase, pass: true }]});
    const install = receipt("install.json", { ...identity, buildCompleteSha256: buildComplete.sha256,
      audit: { files: sdk.files, bytes, archives, snapshot: sdk.snapshot }});
    receipt("configured.json", { ...shared, stage: "configured", inputFiles: sourceInputs });
    const result = { ...shared, stage: "audited", sourceInputs, sdk, archives, buildComplete, install,
      ...extra, buildOnly: true, compiled: true, executed: false, publicationQualified: false };
    receipt("result.json", result);
    return result;
  }
  return { root, admitted, sdkRoot, addFile, alias, audit };
}

const exportsByProfile = {
  "pearl-rank128": [ "pearlhash_cuda_gemm", "pearlhash_cuda_hash" ],
  "pearl-rank256": [ "pearlhash_cuda_gemm", "pearlhash_cuda_hash" ],
  "pearl-compact": [ "compact_gemm", "selector_prepare" ],
};

function writeCudaFile(file, data, mode) {
  return fixtures.writeFile(file, data, { mode, flag: "wx" });
}

function makeHeaderPack(root, sdk = root) {
  const { cudaHeaderResources } = require("../../scripts/native-jit-headers");
  const cutlass = path.join(sdk, "cutlass"), cuda = path.join(sdk, "cuda");
  writeCudaFile(path.join(cutlass, "cute/tensor.hpp"), "// CUTE fixture\n");
  writeCudaFile(path.join(cuda, "cuda_runtime.h"), "// CUDA runtime fixture\n");
  writeCudaFile(path.join(cuda, "cccl/cuda/std/cstdint"), "// CCCL fixture\n");
  const file = path.join(root, "nvrtc-headers.inc"), { source, ...manifest } = cudaHeaderResources([ cutlass, cuda ]);
  writeCudaFile(file, source); writeCudaFile(file + ".json", JSON.stringify(manifest, null, 2) + "\n");
  return { file, roots: manifest.roots };
}

/** Keep this ELF64/EM_CUDA builder self-contained. The fake worker embeds its source. */
function cubin(names, nobits = false) {
  const strings = [ Buffer.from([ 0 ]) ], nameOffsets = new Map();
  let stringBytes = 1;
  for (const name of names) {
    nameOffsets.set(name, stringBytes);
    const encoded = Buffer.from(name + "\0"); strings.push(encoded); stringBytes += encoded.length;
  }
  const stringTable = Buffer.concat(strings), symbols = Buffer.alloc((names.length + 1) * 24);
  for (const [ index, name ] of names.entries()) {
    const offset = (index + 1) * 24;
    symbols.writeUInt32LE(nameOffsets.get(name) || 0, offset);
    symbols[offset + 4] = 0x12; // STB_GLOBAL | STT_FUNC
    symbols.writeUInt16LE(1, offset + 6);
  }
  const sectionOffset = 64, sectionCount = nobits ? 5 : 4, textOffset = sectionOffset + sectionCount * 64;
  const stringsOffset = textOffset + 1, symbolsOffset = stringsOffset + stringTable.length;
  const data = Buffer.alloc(symbolsOffset + symbols.length);
  data.set([ 0x7f, 0x45, 0x4c, 0x46, 2, 1, 1 ], 0);
  data.writeUInt16LE(2, 16); data.writeUInt16LE(190, 18); data.writeUInt32LE(1, 20);
  data.writeBigUInt64LE(BigInt(sectionOffset), 40); data.writeUInt16LE(64, 52);
  data.writeUInt16LE(64, 58); data.writeUInt16LE(sectionCount, 60); data.writeUInt16LE(0, 62);
  const section = (index, type, offset, size, link = 0, entrySize = 0) => {
    const at = sectionOffset + index * 64;
    data.writeUInt32LE(type, at + 4); data.writeBigUInt64LE(BigInt(offset), at + 24);
    data.writeBigUInt64LE(BigInt(size), at + 32); data.writeUInt32LE(link, at + 40);
    data.writeBigUInt64LE(BigInt(entrySize), at + 56);
  };
  section(1, 1, textOffset, 1); section(2, 3, stringsOffset, stringTable.length);
  section(3, 2, symbolsOffset, symbols.length, 2, 24);
  if (nobits) { section(4, 8, data.length + 4096, 1 << 20); }
  data[textOffset] = 0; stringTable.copy(data, stringsOffset); symbols.copy(data, symbolsOffset);
  return data;
}

// The inert compiler worker embeds these functions alongside cubin. Keep its
// diagnostic PTX comment distinct from the bundle fixture's mutation anchor.
function ptx(target, names, version, comment = "// NVRTC fixture") {
  const lines = [ comment, ".version " + version, ".target sm_" + target.match(/\d+/)[0], ".address_size 64",
    ...names.map(name => ".visible .entry " + name + "() { ret; }") ];
  return Buffer.from(lines.join("\n") + "\n\0", "ascii");
}

function cudaArtifact({ compiler, profile, target, format }, includeRoots, names, comment) {
  const { major, minor, supportedArchs } = compiler, compact = profile === "pearl-compact";
  const ptxVersion = format === "ptx" ? (major === 12 ? "8.5" : "9.3") : null;
  const data = format === "ptx" ? ptx(target, names, ptxVersion, comment) : cubin(names);
  const options = [ "--std=c++17", "-DPEARLHASH_RANK=" + (profile === "pearl-rank256" ? 256 : 128),
    "--gpu-architecture=" + target, ...includeRoots.map(root => "--include-path=" + root),
    "--device-as-default-execution-space", "--use_fast_math" ];
  if (compact) { options.push("-DDIRECT_RANK_STRIDE=1"); }
  const source = compact ? "sycl/pearlhash/cuda-compact-kernel.inc" : "sycl/pearlhash/cuda-kernel.inc";
  return { data, metadata: {
    status: "ok", nvrtc: { major, minor }, supportedArchs, profile, source, program: "pearlhash-cute.cu",
    target, format, ptxVersion, includeRoots, options, exports: names, outputBytes: data.length,
  }};
}

function artifactsFor(plan, includeRoots) {
  const names = structuredClone(exportsByProfile);
  return plan.map(job => ({ job, ...cudaArtifact(job, includeRoots, names[job.profile]) }));
}

module.exports = {
  test, describe: test.describe, it: test.it, before: test.before, after: test.after,
  assert, fs, os, path, spawnSync, isDeepStrictEqual, ...cppSource, expectRun, spawnOk,
  ...fixtures, ...policy, ...require("./logic-win-contracts"),
  fixtureTest, directoryTest, plainDirectoryTest, testRows, testRejections, testThrows, testValue,
  compileFlags, discover, linkFlags, run, unavailable, selector, deviceHelper, runSelector,
  isolateHooks, processFixture, mockSocketGlobals, testClosedWrites,
  compilerSelectionTests, rejectChanges, sdkReceipt, staticProofs, usageTests, writeArtifacts,
  llvmProducer, receiptNames, artifactsFor, cubin, cudaArtifact, exportsByProfile, makeHeaderPack, ptx,
  write: writeCudaFile, writeCudaFile,
};
