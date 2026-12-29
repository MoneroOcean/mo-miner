"use strict";

const { test, assert, fs, path, repo, assertThrowsEach, buildCpp, fixtureTest, mkdir, native, read, readJson,
  runNode, suiteBinary, suiteFixture, tempDir, writeFile, writeFiles, writeJson, expectRun, extractCppBlock,
  spawnSync, assertMatches, directoryTest, fixtureTests, rejectCases, sourceTests, testThrows, editJson, testCases,
  testRows, rejectChanges, staticProofs, assertIncludes, assertRows, testRejections, extractBetween,
  patchSource } = require("./common/host-test");
const { gzipSync } = require("node:zlib");
const { validName, packHeaders, collectHeaders, headerResources, cudaHeaderResources,
  cudaHeaderInputs } = require("../scripts/native-jit-headers");
const { cudaHeader } = require("./common/rest-compile-cuda");
const resources = require("../scripts/native-resources");
const { captureRuntimeGraph, dpcppRuntimeGraph, dpcppComponentInputs,
  exportDpcppComponent } = require("../scripts/native-dpcpp-component");
const { fileHash, sourceInputs } = require("../scripts/build-source-inputs");
const { pins, auditArtifactNames, openclInputs } = require("../scripts/native-dpcpp-pins");
const { sdkComponents, sdkSourceFiles, validateSourceRoots } = require("../scripts/prepare-native-sdk-sources");
const { linuxStaticSdkPlan, linuxStaticSdkRecipe, linuxStaticInputs, linuxSdkHeaders, auditLinuxStaticSdk,
  linuxSdkDependencies, buildLinuxStaticSdk, verifyStaticArtifacts,
  verifyStaticDependencies } = require("../scripts/build-native-dpcpp-sdk");
const { nativeSdkLinkInputs } = require("../scripts/build-native-release");
const { linuxSysrootRecord, linuxSysrootReceiptSha256 } = require("../scripts/native-linux-sysroot");

const entry = (name, data = "text") => ({ name, data: Buffer.from(data) });

test.describe("Native JIT header generation", () => {
  test("canonical payloads sort includes reproducibly, preserve subviews/empty files and hash edits", () => {
    assert.deepEqual(packHeaders([ entry("b.h"), entry("a.h", "é-💎") ]), packHeaders([ entry("a.h", "é-💎"), entry("b.h") ]));
    assert.deepEqual(headerResources([ entry("a.h") ]), headerResources([ entry("a.h") ]));
    assert.notEqual(headerResources([ entry("a", "old") ]).sha256, headerResources([ entry("a", "new") ]).sha256);
    assert.ok(packHeaders([ entry("empty", "") ]).length);
    assert.deepEqual(packHeaders([{ name: "a", data: Buffer.from("before").subarray(1, 3) }]), packHeaders([ entry("a", "ef") ]));
  });

  test("rejects invalid names, duplicates, coercion hooks, NUL bytes, non-buffers and out-of-bounds sets", () => {
    for (const name of [ "", "/a", "../a", "a/../b", "a/./b", "a//b", "a/", "C:/a", "a\\b", 'a"', "💎" ]) {
      assert.equal(validName(name), false);
      assert.throws(() => packHeaders([ entry(name) ]), /name/);
    }
    const coerced = { toString() { assert.fail("coercion"); } };
    assertThrowsEach(packHeaders, [
      [[ entry("a", "bad\0text") ], /NUL/ ],
      [[ entry("a"), entry("a") ], /duplicate/ ],
      [[ entry("a"), { name: coerced, data: Buffer.from("x") }], /name/ ],
      [[], /count/ ],
      [ Array.from({ length: 16385 }, (_, i) => entry("a" + i)), /count/ ],
      [[{ name: "a", data: Buffer.alloc(64 << 20, 32) }], /bounds/ ],
      [[{ name: "a", data: { length: 1 }}], /buffers/ ],
    ]);
  });

  test("collects explicit roots, deduplicates identical overlaps, rejects conflicts/links and preserves failed outputs", t => {
    const root = tempDir(t, "mom-jit-headers-");
    writeFiles(root, { outside: "not packed", "include/a": "packed", "a/file": "same", "b/file": "same" });
    assert.deepEqual(collectHeaders([ path.join(root, "include") ]), [ entry("a", "packed") ]);
    assert.equal(collectHeaders([ path.join(root, "a"), path.join(root, "b") ]).length, 1);
    writeFile(path.join(root, "b/file"), "different");
    assert.throws(() => collectHeaders([ path.join(root, "a"), path.join(root, "b") ]), /Conflicting/);

    if (process.platform !== "win32") {
      fs.symlinkSync("../outside", path.join(root, "include/link"));
      assert.throws(() => collectHeaders([ path.join(root, "include") ]), /escapes/);
      const cycle = mkdir(path.join(root, "cycle-root"));
      fs.symlinkSync(".", path.join(cycle, "cycle"));
      assert.throws(() => collectHeaders([ cycle ]), /cycles/);
    }

    const output = writeFile(path.join(root, "headers.inc"), "preserve");
    assert.equal(runNode("scripts/native-jit-headers.js", [ output, path.join(root, "absent") ]).status, 1);
    assert.equal(fs.readFileSync(output, "utf8"), "preserve");
  });
});

test.describe("Native CUDA SDK header generation", () => {
  const expectedCuda = () => headerResources([
    entry("cuda_runtime.h", "runtime"), entry("cute/tensor.hpp", "tensor"), entry("cuda/std/cstdint", "stdint"),
  ]);
  function sdk(t, nested = false) {
    const root = tempDir(t, "mom-jit-headers-"), include = path.join(root, "CUDA include"),
      cutlass = path.join(root, "CUTLASS include"), output = path.join(root, "headers.inc");
    writeFiles(root, {
      "CUDA include/cuda_runtime.h": "runtime",
      "CUTLASS include/cute/tensor.hpp": "tensor",
      [`CUDA include/${nested ? "cccl/" : ""}cuda/std/cstdint`]: "stdint",
    });
    const run = (roots = [ include, cutlass ]) => runNode("scripts/native-jit-headers.js", [ output, ...roots ], { timeout: 10000 });
    return { root, include, cutlass, output, write: (name, data) => writeFile(path.join(root, name), data), run };
  }

  test("normalizes flat and nested CCCL namespaces without duplicating cccl aliases", t => {
    const nested = sdk(t, true);
    assert.equal(nested.run().status, 0);
    assert.deepEqual(readJson(nested.output + ".json").sha256, expectedCuda().sha256);
    assert.equal(readJson(nested.output + ".json").count, 3);

    const subroot = sdk(t, true);
    assert.equal(subroot.run([ subroot.include, path.join(subroot.include, "cccl"), subroot.cutlass ]).status, 0);
    assert.equal(readJson(subroot.output + ".json").count, 3);

    const flat = sdk(t);
    assert.equal(flat.run().status, 0);
    assert.equal(fs.readFileSync(flat.output, "utf8"), expectedCuda().source);
  });

  for (const [ title, nested, prepare, pattern ] of [
    [ "missing CUTE fails before overwriting an existing SDK pack", false, f => {
      fs.unlinkSync(path.join(f.cutlass, "cute/tensor.hpp"));
      writeFile(f.output, "preserve");
    }, /cute\/tensor\.hpp/ ],
    [ "missing standard headers cannot produce a nominally complete CUDA pack", false,
      f => fs.unlinkSync(path.join(f.include, "cuda/std/cstdint")), /cuda\/std\/cstdint/ ],
    [ "empty required headers are rejected like the runtime decoder rejects them", false,
      f => f.write("CUDA include/cuda_runtime.h", ""), /cuda_runtime\.h/ ],
    [ "CUTE is never discovered outside explicitly selected SDK roots", false,
      f => [ f.include ], /cute\/tensor\.hpp/ ],
    [ "conflicting canonical headers cannot silently shadow one another", true, f => {
      f.write("CUDA include/nv/target", "old");
      f.write("CUDA include/cccl/nv/target", "different");
    }, /Conflicting JIT include: nv\/target/ ],
    [ "input root count remains bounded before filesystem discovery", false,
      f => Array.from({ length: 9 }, (_, i) => path.join(f.root, "absent" + i)), /bounded JIT include roots/ ],
  ]) {
    test(title, t => {
      const f = sdk(t, nested), customRoots = prepare(f), hadPreserve = fs.existsSync(f.output);
      const r = f.run(Array.isArray(customRoots) ? customRoots : undefined);
      assert.equal(r.status, 1);
      assert.match(r.stderr, pattern);
      assert.equal(fs.existsSync(f.output), hadPreserve);
      if (hadPreserve) { assert.equal(fs.readFileSync(f.output, "utf8"), "preserve"); }
    });
  }

  fixtureTest("normalization cannot follow a CCCL link outside the selected SDK", sdk, { skip: process.platform === "win32" }, (f) => {
    f.write("outside/cuda/std/cstdint", "not selected");
    fs.symlinkSync(path.join(f.root, "outside"), path.join(f.include, "cccl"));
    const r = f.run();
    assert.equal(r.status, 1);
    assert.match(r.stderr, /escapes/);
  });
});

test.describe("Native CUDA prebuilt SDK admission", () => {
  function pack(t) {
    const root = tempDir(t, "mom-jit-headers-"), include = path.join(root, "include"),
      file = path.join(root, "headers.inc"), metadata = file + ".json";
    writeFiles(include, Object.fromEntries([ "cuda_runtime.h", "cute/tensor.hpp", "cuda/std/cstdint" ].map(n => [ n, n ])));
    const { source, ...manifest } = cudaHeaderResources([ include ]);
    writeFile(file, source);
    writeJson(metadata, manifest);
    return { root, include, file, metadata, source, manifest };
  }

  test("freezes source/sidecar hashes, isolates NVRTC API headers and catches metadata tampering during copy", t => {
    const f = pack(t), result = cudaHeaderInputs(f.file);
    assert.deepEqual(Object.keys(result.files), [ f.file, f.metadata ]);
    assert.equal(result.files[f.file], f.manifest.sourceSha256);
    assert.match(result.files[f.metadata] || "", /^[0-9a-f]{64}$/);
    assert.deepEqual(result.manifest, f.manifest);

    const api = path.join(f.root, "compiler"), output = mkdir(path.join(f.root, "output"));
    writeFiles(api, { "nvrtc.h": "selected API", "driver_types.h": "must not shadow runtime" });
    const built = require("../scripts/native-gpu-build").cudaBuildHeaders(api, output, f.file, []);
    assert.deepEqual(fs.readdirSync(built.include), [ "nvrtc.h" ]);
    assert.equal(fs.readFileSync(path.join(built.include, "nvrtc.h"), "utf8"), "selected API");
    assert.equal(fs.readFileSync(path.join(output, "nvrtc-headers.inc"), "utf8"), f.source);
    assert.equal(built.files[f.file], f.manifest.sourceSha256);

    const out2 = mkdir(path.join(f.root, "output-race")), copy = fs.copyFileSync;
    t.mock.method(fs, "copyFileSync", (src, dst, mode) => {
      copy(src, dst, mode);
      if (src === f.file) { fs.appendFileSync(f.metadata, "\n"); }
    });
    assert.throws(() => require("../scripts/native-gpu-build").cudaBuildHeaders(api, out2, f.file, []), /changed during admission/);
  });

  test("rejects relative, missing, changed, out-of-bounds, malformed and nonregular prebuilt packs", t => {
    assert.throws(() => cudaHeaderInputs("absent.inc"), /absolute/);
    for (const [ mutate, pattern ] of [
      [ f => fs.unlinkSync(f.metadata), /ENOENT/ ],
      [ f => fs.unlinkSync(f.file), /ENOENT/ ],
      [ f => fs.appendFileSync(f.file, "\n// changed\n"), /Incomplete or changed/ ],
      [ f => writeFile(f.metadata, "{"), SyntaxError ],
      [ f => writeFile(f.metadata, Buffer.alloc((8 << 20) + 1, 32)), /excessive/ ],
      [ f => { fs.unlinkSync(f.file); fs.mkdirSync(f.file); }, /regular file/ ],
      [ f => { fs.unlinkSync(f.metadata); fs.mkdirSync(f.metadata); }, /regular file/ ],
    ]) {
      const f = pack(t);
      mutate(f);
      assert.throws(() => cudaHeaderInputs(f.file), pattern);
    }
    const f = pack(t);
    for (const patch of [
      ...[[], [ "cuda_runtime.h" ], [ "cuda_runtime.h", "cute/tensor.hpp", "cute/tensor.hpp" ],
        [ ...f.manifest.requiredHeaders, "other.h" ]].map(requiredHeaders => ({ requiredHeaders })),
      ...[[ "count", 2 ], [ "count", 3.5 ], [ "count", 16385 ], [ "bytes", 11 ], [ "bytes", (64 << 20) + 1 ],
        [ "compressedBytes", 0 ], [ "compressedBytes", Infinity ], [ "compressedBytes", (64 << 20) + 1 ]]
        .map(([ k, v ]) => ({ [k]: v })),
      { sourceSha256: "0".repeat(64) }, { sha256: "not hex" }, { sha256: "A".repeat(64) },
    ]) {
      writeJson(f.metadata, { ...f.manifest, ...patch });
      assert.throws(() => cudaHeaderInputs(f.file), /Incomplete or changed/);
    }
  });
});

test.describe("Native Pearl JIT resource integration", () => {
  const search = read("sycl/pearlhash/cuda-search.inc"), build = read("scripts/native-gpu-build.js"),
    pearl = read("sycl/pearlhash/pearlhash.cpp");
  for (const [ title, text, pattern ] of [
    [ "GPU builds use the same bounded header generator as compiler proofs", build, /require\("\.\/native-jit-headers"\)[\s\S]*cudaHeaderResources\(roots\)/ ],
    [ "the compiler archive trio comes from one selected SDK", build, /path\.join\(compilerLib, `lib\$\{name\}\.a`\)/ ],
    [ "the isolated compiler SDK does not replace the application runtime SDK", build, /process\.env\["MOM_AOT_NVRTC_SDK"\][\s\S]*"-isystem", selected\.include, "-isystem", cudaInclude/ ],
    [ "native program creation passes memory-only names and exact source arrays", search, /#if defined\(MOM_EMBEDDED_NVRTC_HEADERS\)\s+includes\.count\(\), includes\.sources\(\), includes\.names\(\)\);/ ],
    [ "Engineering creation retains the original zero-header API", search, /#else\s+0, nullptr, nullptr\);/ ],
    [ "native include admission decodes once without SDK existence probes", search, /static const mom::JitHeaders& compiler_headers\(\) \{\s+\/\/[^\n]*\n\s+static const mom::JitHeaders headers\(embedded_resource/ ],
    [ "every embedded header participates in the compiled-code cache identity", search, /key_stream << '\\0' << "embedded-headers" << '\\0' << kJitHeadersSha256/ ],
    [ "incomplete bundles fail admission before NVRTC could probe disk includes", search, /"cuda_runtime\.h", "cute\/tensor\.hpp", "cuda\/std\/cstdint"[\s\S]*headers\.find\(name\)\.empty\(\)/ ],
    [ "Engineering disk include paths remain under the non-embedded branch", search, /#if !defined\(MOM_EMBEDDED_NVRTC_HEADERS\)\s+"--include-path="/ ],
    [ "AdaptiveCpp compact admission is conditional on the qualified native resource path", pearl + "\n" + search,
      /!defined\(MOM_SYCL_ADAPTIVECPP\) \|\| defined\(MOM_EMBEDDED_NVRTC_HEADERS\)[\s\S]*require_compact\(driver, rtc, device, major, minor, compiler_major, compiler_minor\)/ ],
  ]) {
    test(title, () => assert.match(text, pattern));
  }
});

test.describe("Native JIT in-memory header decoder", { skip: process.platform !== "linux" }, () => {
  const decoder = suiteBinary("mom-jit-decoder-", [ native("jit-headers.cpp"), "-lz" ]);
  const canonical = packHeaders([ entry("a.h", "é-💎"), entry("z/empty", "") ]);
  const run = (status, bytes, size = bytes.length, compressed = false) =>
    expectRun(decoder.executable, [ (compressed ? bytes : gzipSync(bytes)).toString("hex"), String(size) ], { status, timeout: 5000 });
  const mutated = edit => { const bytes = Buffer.from(canonical); edit(bytes); return [ bytes ]; };

  test("actual decoder preserves UTF-8, empty files, sorted lookup and pointer ownership", () => {
    const r = run(0, canonical);
    assert.equal(r.stdout, "2\na.h c3a92df09f928e\nz/empty \n");
  });

  for (const [ title, makeArgs ] of [
    [ "gzip corruption is rejected", () => { const z = gzipSync(canonical); z[z.length - 1] ^= 1; return [ z, canonical.length, true ]; } ],
    [ "truncated gzip is rejected", () => [ gzipSync(canonical).subarray(0, 12), canonical.length, true ] ],
    [ "extra gzip members or trailing compressed bytes are rejected", () => [ Buffer.concat([ gzipSync(canonical), Buffer.from([ 1 ]) ]), canonical.length, true ] ],
    [ "claimed oversized decompression is rejected before allocation", () => [ canonical, (64 << 20) + 1 ] ],
    [ "incorrect decompressed byte counts fail closed", () => [ canonical, canonical.length - 1 ] ],
    [ "unknown framing cannot reach the JIT", () => mutated(d => { d[0] = 0; }) ],
    [ "zero file counts are rejected", () => mutated(d => d.writeUInt32LE(0, 8)) ],
    [ "overflowing file counts are rejected", () => mutated(d => d.writeUInt32LE(0xffffffff, 8)) ],
    [ "overflowing name lengths are rejected", () => mutated(d => d.writeUInt32LE(0xffffffff, 12)) ],
    [ "overflowing data lengths are rejected", () => mutated(d => d.writeUInt32LE(0xffffffff, 16)) ],
    [ "unterminated names cannot read outside the payload", () => mutated(d => { d[23] = 65; }) ],
    [ "embedded source NUL cannot silently alter the compile input", () => mutated(d => { d[24] = 0; }) ],
    [ "escaping virtual includes are rejected independently of the generator", () => mutated(d => d.write("../", 20)) ],
    [ "unordered names cannot corrupt binary lookup", () => mutated(d => d.write("zzh", 20)) ],
    [ "trailing uncompressed bytes cannot hide a second payload", () => [ Buffer.concat([ canonical, Buffer.from([ 0 ]) ]) ] ],
  ]) {
    test(title, () => run(1, ...makeArgs()));
  }
});

test.describe("Pearl mixed-backend proof geometry", { skip: process.platform !== "linux" }, () => {
  const source = read("sycl/pearlhash/sycl-search.inc");
  const signature = source.match(/template <int ER, int EC,[\s\S]*?(?=\/\/ Submit the selected portable\/native SYCL tile)/)?.[0];
  const start = source.indexOf("static void search(sycl::queue&"), end = source.indexOf("\n#endif // !MOM_PEARLHASH_ESIMD_TU", start);
  for (const flags of [[], [ "-DMOM_SYCL_HAS_HIP" ], [ "-DMOM_SYCL_HAS_CUDA" ], [ "-DMOM_SYCL_ADAPTIVECPP_CUDA" ],
    [ "-DMOM_SYCL_HAS_HIP", "-DMOM_SYCL_ADAPTIVECPP_CUDA" ]]) {
    test(`${flags.join(" ") || "portable"}: dispatch keeps each proof geometry`, t => {
      assert.ok(signature && start > 0 && end > start, "Missing maintained search declaration/dispatch");
      const root = tempDir(t, "mom-jit-headers-"), binary = path.join(root, "dispatch");
      writeFiles(root, {
        "signature.inc": (signature.includes("#else") ? "#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)\n" : "") + signature,
        "dispatch.inc": source.slice(start, end),
      });
      buildCpp(binary, [ ...flags, "-I", root, "-I", path.join(repo, "sycl/pearlhash"),
        native("pearlhash-search-profiles.cpp") ], { flags: [ "-std=c++17", "-O2" ]});
      expectRun(binary, [], { timeout: 5000, env: { ...process.env, MOM_PEARLHASH_AMD_DP4A_TILE: "" }});
    });
  }
});

test.describe("Pearl producer and compiler-feature routing", { skip: process.platform !== "linux" }, () => {
  const profiles = [
    { name: "generic SSCP", tensor: false, flags: [ "-DMOM_SYCL_ADAPTIVECPP", "-D__ACPP_ENABLE_LLVM_SSCP_TARGET__" ]},
    { name: "SSCP on NVIDIA", tensor: false, flags: [ "-DMOM_SYCL_ADAPTIVECPP", "-D__ACPP_ENABLE_LLVM_SSCP_TARGET__", "-D__NVPTX__" ]},
    { name: "legacy SSCP flag", tensor: false, flags: [ "-DMOM_SYCL_ADAPTIVECPP", "-D__HIPSYCL_ENABLE_LLVM_SSCP_TARGET__" ]},
    { name: "direct NVPTX", tensor: true, flags: [ "-D__NVPTX__" ]},
    { name: "legacy CUDA", tensor: true, flags: [ "-DMOM_SYCL_ADAPTIVECPP", "-D__NVPTX__", "-D__CUDA_ARCH__=800" ]},
  ];
  const producer = suiteFixture("mom-pearl-producer-", root => {
    const matrix = read("sycl/pearlhash/matrix.inc");
    const producer = extractCppBlock(matrix, "      a_event = q.parallel_for(sycl::range<1>(a_elements),");
    const state = read("sycl/pearlhash/state.inc");
    const field = state.indexOf("  const bool cuda_tensor"), begin = state.lastIndexOf("#if", field);
    writeFiles(root, {
      "producer.inc": producer.slice(producer.indexOf("{")),
      "tensor.inc": state.slice(begin, state.indexOf("#endif", field) + 6) + "\n",
    });
    for (const [ index, profile ] of profiles.entries()) {
      buildCpp(path.join(root, String(index)), [ "-DMOM_SYCL_HAS_CUDA", `-DMOM_TEST_CUDA_TENSOR=${Number(profile.tensor)}`,
        ...profile.flags, "-I", root, native("pearlhash-compiler-routes.cpp") ], { flags: [ "-std=c++17", "-O2" ]});
    }
  });

  for (const [ index, profile ] of profiles.entries()) {
    for (const mode of [ "packed", "portable", "tiled" ]) {
      test(`${profile.name}: ${mode} producer and executable tensor admission`, () => {
        expectRun(path.join(producer.directory, String(index)), [ mode ], { timeout: 5000 });
      });
    }
  }
});

test.describe("Native CUDA image runtime", { concurrency: false }, () => {
  directoryTest("native CUDA image selector and module-load retry policy run in a CPU harness", "mom-cuda-image-runtime-", (scratch, t) => {
    fs.writeFileSync(path.join(scratch, "cuda.h"), cudaHeader);
    fs.writeFileSync(path.join(scratch, "cuda-images.inc"), String.raw`
#include <string_view>
static std::string_view embedded_resource(std::string_view name) {
  static constexpr char cubin[] = "registry-cubin";
  static constexpr char ptx[] = "registry-ptx";
  if (name == "registry-sm80-cubin") return {cubin, sizeof(cubin) - 1};
  if (name == "registry-compute75-ptx-compatibility") return {ptx, sizeof(ptx) - 1};
  return {};
}
static constexpr mom::cuda_images::CudaImageRow kCudaImageRows[] = {
  {"registry", 80, true, false, "registry-sm80-cubin"},
  {"registry", 75, false, true, "registry-compute75-ptx-compatibility"},
};
`);
    fs.writeFileSync(path.join(scratch, "runtime.cpp"), String.raw`
#include <cassert>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string_view>
#include "cuda-images.h"
#include "cuda-api.h"

using mom::cuda_images::Blob;
using mom::cuda_images::Candidates;
using mom::cuda_images::CudaImageRow;
using mom::cuda_images::Kind;

static CUmodule fakeModule(std::uintptr_t value) { return reinterpret_cast<CUmodule>(value); }

struct Resource { const char* name; std::string_view bytes; };
static const Resource resources[] = {
  {"rank-primary-80", std::string_view("ptx80\0", 6)},
  {"rank-primary-86", std::string_view("ptx86\0", 6)},
  {"rank-compat-86", std::string_view("compat86\0", 9)},
  {"rank-compat-90", std::string_view("compat90\0", 9)},
  {"rank-cubin-90", std::string_view("cubin90\0", 8)},
  {"fallback-75", std::string_view("fallback75\0", 11)},
  {"fallback-80", std::string_view("fallback80\0", 11)},
  {"shared", std::string_view("shared\0", 7)},
  {"unique-80", std::string_view("unique80\0", 9)},
  {"compact-120", std::string_view("compact120\0", 11)},
};

static std::string_view lookup(std::string_view name) {
  for (const auto& resource : resources)
    if (name == resource.name)
      return resource.bytes;
  return {};
}

struct ExpectedImage {
  const char* resource = nullptr;
  int arch = 0;
  Kind kind = Kind::ptx;
};

template <std::size_t N>
static void check_images(std::string_view profile, int sm, const CudaImageRow (&rows)[N],
                         ExpectedImage primary = {}, ExpectedImage compatibility = {}) {
  const auto found = mom::cuda_images::select(profile, sm, rows, N, lookup);
  const auto check = [](const Blob& actual, const ExpectedImage& expected) {
    if (!expected.resource) {
      assert(!actual.data);
      return;
    }
    assert(actual.data && actual.kind == expected.kind && actual.arch == expected.arch);
    assert(std::string_view(actual.data, actual.size) == lookup(expected.resource));
  };
  check(found.primary, primary);
  check(found.compatibility, compatibility);
}

static void test_selection() {
  const CudaImageRow rank128[] = {
    {"pearl-rank128", 80, false, false, "rank-primary-80"},
    {"pearl-rank128", 86, false, false, "rank-primary-86"},
    {"pearl-rank128", 86, false, true, "rank-compat-86"},
    {"pearl-rank128", 90, true, false, "rank-cubin-90"},
    {"pearl-rank128", 90, false, true, "rank-compat-90"},
    {"pearl-rank128", 92, false, true, "not-for-sm90"},
  };
  check_images("pearl-rank128", 90, rank128, {"rank-cubin-90", 90, Kind::cubin}, {"rank-compat-90", 90});

  const CudaImageRow rank256[] = {
    {"pearl-rank256", 80, false, false, "rank-primary-80"},
    {"pearl-rank256", 86, false, false, "rank-primary-86"},
    {"pearl-rank256", 89, false, true, "rank-compat-86"},
    {"pearl-rank256", 90, false, true, "rank-compat-90"},
    {"pearl-rank256", 100, true, false, "rank-cubin-90"},
  };
  check_images("pearl-rank256", 90, rank256, {"rank-primary-86", 86}, {"rank-compat-90", 90});

  const CudaImageRow fallback[] = {
    {"fallback-test", 75, false, true, "fallback-75"},
    {"fallback-test", 80, false, true, "fallback-80"},
    {"fallback-test", 86, false, true, "above-sm"},
  };
  check_images("fallback-test", 80, fallback, {"fallback-80", 80}, {"fallback-75", 75});

  const CudaImageRow duplicate[] = {
    {"duplicate", 80, false, false, "shared"},
    {"duplicate", 90, false, true, "shared"},
    {"duplicate", 80, false, true, "unique-80"},
  };
  check_images("duplicate", 90, duplicate, {"shared", 80}, {"unique-80", 80});

  const CudaImageRow compact[] = {
    {"pearl-compact", 120, true, false, "compact-120"},
    {"pearl-compact", 120, false, true, "rank-compat-90"},
  };
  check_images("pearl-compact", 120, compact, {"compact-120", 120, Kind::cubin});
  check_images("pearl-compact", 121, compact);
  check_images("pearl-compact", 119, compact);
  check_images("missing-profile", 90, rank128);

  const CudaImageRow native_profiles[] = {
    {"pearl-rank128", 80, false, false, "rank-primary-80"},
    {"pearl-rank256", 80, false, false, "rank-primary-80"},
  };
  // These images accelerate SM80+ only; older/unknown devices must retain their SYCL route.
  for (const int sm : {0, 50, 52, 60, 61, 70, 75, 79, 1000}) {
    for (const char* profile : {"pearl-rank128", "pearl-rank256"}) check_images(profile, sm, native_profiles);
  }
  // A future GPU receives the newest PTX at or below its SM for the driver JIT.
  for (const int sm : {121, 130, 200, 999}) check_images("pearl-rank128", sm, native_profiles, {"rank-primary-80", 80});
  check_images("pearl-rank128", 0, native_profiles);
}

static constexpr int kDriver = 13030;

struct Attempt {
  const char* image;
  CUresult status;
  std::uintptr_t handle;
};

// The loader can write a handle even on failure. Each retry must start clean.
static void expect_load(const Candidates& candidates, int driver, std::initializer_list<Attempt> attempts,
                        CUresult expected, std::uintptr_t initial = 0) {
  CUmodule module = initial ? fakeModule(initial) : nullptr;
  auto next = attempts.begin();
  const CUresult result = mom::cuda_load_image_candidates(candidates, &module, [&](CUmodule* output, const void* image) {
    assert(next != attempts.end() && next->image == image && !*output);
    if (next->handle) *output = fakeModule(next->handle);
    return (next++)->status;
  }, driver, "test");
  assert(result == expected && next == attempts.end());
  if (expected != CUDA_SUCCESS) assert(!module);
  else {
    assert(attempts.size() > 0);
    const auto handle = (next - 1)->handle;
    if (handle) assert(module == fakeModule(handle));
  }
}

static void test_loader_retries() {
  const Candidates candidates{
    Blob{"primary", 7, Kind::cubin, 90}, Blob{"compatibility", 12, Kind::ptx, 86}};
  const auto first = candidates.primary.data, second = candidates.compatibility.data;
  for (const CUresult error : {CUDA_ERROR_INVALID_IMAGE, CUDA_ERROR_NO_BINARY_FOR_GPU,
                              CUDA_ERROR_INVALID_PTX, CUDA_ERROR_UNSUPPORTED_PTX_VERSION})
    expect_load(candidates, kDriver, {{first, error, 2}, {second, CUDA_SUCCESS, 3}}, CUDA_SUCCESS, 1);

  const CUresult stop[] = {CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_INVALID_CONTEXT,
                           CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_JIT_COMPILER_NOT_FOUND, 777};
  for (const CUresult error : stop) expect_load(candidates, kDriver, {{first, error, 8}}, error, 9);
  expect_load(candidates, kDriver, {{first, CUDA_SUCCESS, 4}}, CUDA_SUCCESS);

  const Candidates second_only{Blob{}, Blob{"only", 4, Kind::ptx, 80}};
  expect_load(second_only, kDriver, {{second_only.compatibility.data, CUDA_SUCCESS, 0}}, CUDA_SUCCESS, 4);
  expect_load({}, kDriver, {}, CUDA_ERROR_INVALID_IMAGE, 7);
  assert(mom::cuda_load_image_candidates(candidates, nullptr,
      [&](CUmodule*, const void*) { assert(false); return CUDA_SUCCESS; }, kDriver, "test") ==
      CUDA_ERROR_INVALID_VALUE);
}

// CUDA 12 CUBINs (ELF OS/ABI 0x33, ABI version 7) load on any driver; CUDA 13 ones (0x41, version 8) need a CUDA 13
// driver and are skipped below it for the next candidate. Short or foreign input keeps loading as before.
static std::string elf_ident(unsigned char osabi, unsigned char version) {
  std::string image("\x7f" "ELF\x02\x01\x01", 7);
  image += static_cast<char>(osabi);
  image += static_cast<char>(version);
  image.resize(64, '\0');
  return image;
}

static void test_driver_floor() {
  const std::string cuda12 = elf_ident(0x33, 7), cuda13 = elf_ident(0x41, 8), ptx = ".version 9.2\n.target sm_86\n";
  assert(mom::cuda_image_major(cuda12.data(), cuda12.size()) == 0);
  assert(mom::cuda_image_major(cuda13.data(), cuda13.size()) == 13);
  assert(mom::cuda_image_major(elf_ident(0x33, 8).data(), 64) == 13);
  assert(mom::cuda_image_major(elf_ident(0x41, 7).data(), 64) == 13);
  assert(mom::cuda_image_major(ptx.data(), ptx.size()) == 0);
  // Truncated identifications are never read past their size.
  for (size_t size = 0; size < 16; ++size) assert(mom::cuda_image_major(cuda13.data(), size) == 0);
  assert(mom::cuda_image_major(nullptr, 64) == 0);
  assert(mom::cuda_driver_loads(12040, 0) && mom::cuda_driver_loads(12090, 12) && !mom::cuda_driver_loads(12090, 13));
  assert(mom::cuda_driver_loads(13000, 13) && mom::cuda_driver_loads(13020, 13) && !mom::cuda_driver_loads(0, 13));

  const Candidates candidates{Blob{cuda13.data(), cuda13.size(), Kind::cubin, 120},
                              Blob{ptx.data(), ptx.size(), Kind::ptx, 80}};
  for (const int driver : {12040, 12080, 12090})
    expect_load(candidates, driver, {{candidates.compatibility.data, CUDA_SUCCESS, 5}}, CUDA_SUCCESS);
  expect_load(candidates, 13000, {{candidates.primary.data, CUDA_SUCCESS, 6}}, CUDA_SUCCESS);
  // No PTX candidate remains on an older driver. Leave the caller on SYCL.
  expect_load({candidates.primary, {}}, 12080, {}, CUDA_ERROR_INVALID_IMAGE, 6);
}

static void test_embedded_registry() {
  const auto selected = mom::cuda_images::select_embedded("registry", 80);
  assert(selected.primary.data && selected.primary.kind == Kind::cubin && selected.primary.arch == 80);
  assert(std::string_view(selected.primary.data, selected.primary.size) == "registry-cubin");
  assert(selected.compatibility.data && selected.compatibility.arch == 75);
  assert(std::string_view(selected.compatibility.data, selected.compatibility.size) == "registry-ptx");

  // The shared C bridge accepts a bounded view, not a C++ string or a NUL-terminated name.
  const char profile[] = {'r', 'e', 'g', 'i', 's', 't', 'r', 'y', 'x'};
  Candidates output;
  mom::cuda_images::mom_cuda_images_select_embedded(profile, 8, 80, &output);
  assert(output.primary.data == selected.primary.data && output.primary.size == selected.primary.size);
  const auto reject = [&](const char* name, size_t length) {
    output = selected;
    mom::cuda_images::mom_cuda_images_select_embedded(name, length, 80, &output);
    assert(!output.primary.data && !output.compatibility.data);
  };
  reject(nullptr, 8);
  reject(profile, 129);
  reject(profile, 0);
  mom::cuda_images::mom_cuda_images_select_embedded(profile, 8, 80, nullptr);
}

int main() {
  test_selection();
  test_loader_retries();
  test_driver_floor();
  test_embedded_registry();
}
`);

    const candidates = process.env["CXX"] ? [ process.env["CXX"] ] :
      process.platform === "win32" ? [ "clang-cl", "cl", "g++", "clang++" ] : [ "c++", "clang++", "g++" ];
    let compiler = "", msvc = false;
    for (const candidate of candidates) {
      const name = path.basename(candidate).toLowerCase();
      const isMsvc = name === "cl" || name === "cl.exe" || name === "clang-cl" || name === "clang-cl.exe";
      const probe = spawnSync(candidate, [ isMsvc && (name === "cl" || name === "cl.exe") ? "/?" : "--version" ],
        { encoding: "utf8", timeout: 10000 });
      if (!probe.error) { compiler = candidate; msvc = isMsvc; break; }
    }
    if (!compiler) { t.skip("no host C++ compiler is available for the CPU harness"); return; }
    const binary = path.join(scratch, "runtime-test");
    const sources = [ path.join(scratch, "runtime.cpp"), path.join(repo, "sycl/cuda-images.cpp") ];
    const args = msvc ? [ "/nologo", "/std:c++17", "/EHsc", "/W4", "/DMOM_EMBEDDED_CUDA_IMAGES",
      "/DMOM_SYCL_HAS_CUDA", `/I${scratch}`, `/I${path.join(repo, "sycl")}`,
      ...sources, `/Fe:${binary}.exe` ] : [ "-std=c++17", "-Wall", "-Wextra", "-Werror",
      "-DMOM_EMBEDDED_CUDA_IMAGES", "-DMOM_SYCL_HAS_CUDA", `-I${scratch}`,
      `-I${path.join(repo, "sycl")}`, ...sources, "-o", binary,
      ...(process.platform === "win32" ? [] : [ "-ldl" ] ) ];
    expectRun(compiler, args, { timeout: process.platform === "win32" ? 60000 : 30000 });
    expectRun(process.platform === "win32" && msvc ? binary + ".exe" : binary, [], { timeout: 10000 });
  });

  test("native CUDA image paths do not include NVRTC API, header-pack, or cache code", () => {
    const api = read("sycl/cuda-api.h"), pearlAlias = read("sycl/pearlhash/cuda-jit.inc");
    const pearl = read("sycl/pearlhash/cuda-search.inc"), pearlCpp = read("sycl/pearlhash/pearlhash.cpp");
    assert.match(api, /#if defined\(MOM_EMBEDDED_CUDA_IMAGES\)[\s\S]*?#include "cuda-images\.h"[\s\S]*?#else[\s\S]*?#include "nvrtc-api\.h"/);
    assert.match(pearlAlias, /#if !defined\(MOM_EMBEDDED_CUDA_IMAGES\)[\s\S]*?using PearlHashNvrtcApi = mom::NvrtcApi/);
    assert.match(pearl, /#if !defined\(MOM_EMBEDDED_CUDA_IMAGES\)[\s\S]*?compiler_headers\(\)/);
    assert.match(pearlCpp, /!defined\(MOM_EMBEDDED_CUDA_IMAGES\)[\s\S]*?#include "\.\.\/jit-cache\.h"/);
  });

  test("embedded accelerators retain the SM80 gate and optional SYCL fallback", () => {
    const pearl = read("sycl/pearlhash/cuda-search.inc");
    const supports = extractCppBlock(pearl,
      "  static bool supports(sycl::queue& q, std::string* const reason = nullptr)");
    assert.match(supports, /if \(major < 8\)\s*return unavailable\(/);
    const pearlEnsure = extractCppBlock(pearl,
      "  bool ensure(sycl::queue& q, const Buffers& b, int m, int n, int k, int rank)");
    assert.ok(pearlEnsure.indexOf("if (!supports(q)") < pearlEnsure.indexOf("select_embedded("));
    // Optional image rejection must clean up and leave the complete SYCL path usable.
    assert.match(pearlEnsure, /catch \(const std::string& error\) \{\s*release\(\);/);
    assertMatches(pearlEnsure, [ /catch \(const std::exception& error\) \{\s*release\(\);/, /return enabled;/ ]);
  });
});

const script = path.join(__dirname, "../scripts/native-resources.js");

/** Create only this test's disposable build inputs. */
function fixture(t) {
  const directory = tempDir(t, "mom-resource-");
  const input = path.join(directory, "input.bc"), output = path.join(directory, "resources.inc");
  return { input, output, args: [ script, output, "input.bc", input ]};
}

test.describe("Native immutable compiler resources", () => {
  test("preserves binary NUL and high bytes without encoding conversion", () => {
    const output = resources([{ name: "input.bc", data: Buffer.from([ 0, 127, 128, 255 ]) }]);
    assert.match(output, /0x00,0x7f,0x80,0xff/);
  });
  test("preserves exact Buffer view ranges", () => {
    const data = Buffer.from([ 1, 2, 3 ]).subarray(1, 2), output = resources([{ name: "x", data }]);
    assert.match(output, /0x02,/); assert.doesNotMatch(output, /0x01|0x03/);
  });
  test("emits immutable static data with explicit byte lengths", () => {
    const output = resources([{ name: "input.bc", data: Buffer.from("data") }]);
    assert.match(output, /static constexpr unsigned char resource_0\[\]/); assert.match(output, /sizeof\(resource_0\)/);
  });
  test("unknown names return no resource rather than opening a path", () => {
    const output = resources([{ name: "x", data: Buffer.from("data") }]);
    assert.match(output, /return \{\};/); assert.doesNotMatch(output, /fopen|ofstream|dlopen|load_library/);
  });
  rejectCases(name => resources([{ name, data: Buffer.from("x") }]), /name/, [
    [ "resource names cannot inject generated code", 'x";evil()' ],
    [ "filesystem paths cannot be used as resource keys", "../x", "/x" ],
    [ "resource names cannot rely on implicit string coercion", 123 ],
  ]);
  testThrows("duplicate symbolic resources are rejected",
    () => resources([{ name: "x", data: Buffer.from("a") }, { name: "x", data: Buffer.from("b") }]), /duplicate/);
  rejectCases(data => resources([{ name: "x", data }]), /bounds/, [
    [ "empty bitcode cannot masquerade as a present resource", Buffer.alloc(0) ],
    [ "arbitrary objects cannot supply forged byte buffers", { length: 1 }],
  ]);
  testThrows("aggregate size is bounded before generating any C++",
    () => resources([{ name: "first", data: Buffer.allocUnsafe(32 << 20) },
      { name: "second", data: Buffer.allocUnsafe((32 << 20) + 1) }]), /bounds/);
  test("input ordering is reproducible and independent resources have unique symbols", () => {
    const input = [{ name: "first.bc", data: Buffer.from("one") }, { name: "second.bc", data: Buffer.from("two") }];
    assert.equal(resources(input), resources(input)); assert.match(resources(input), /resource_1\[\]/);
  });
  const cli = fixtureTests({}, fixture);
  cli("build CLI uses the same binary-preserving generator", ({ input, output, args }) => {
    const data = Buffer.from([ 0, 128, 255 ]);
    fs.writeFileSync(input, data);
    expectRun(process.execPath, args);
    assert.equal(fs.readFileSync(output, "utf8"), resources([{ name: "input.bc", data }]));
  });
  cli("incomplete CLI arguments do not create output", ({ output }) => {
    expectRun(process.execPath, [ script, output, "input.bc" ], { status: 1, stderr: /Usage/ });
    assert.equal(fs.existsSync(output), false);
  });
  cli("a missing build input cannot replace an existing resource header", ({ output, args }) => {
    fs.writeFileSync(output, "preserved");
    expectRun(process.execPath, args, { status: 1 });
    assert.equal(fs.readFileSync(output, "utf8"), "preserved");
  });
  cli("changed build inputs regenerate resources without stale bytes", ({ input, output, args }) => {
    for (const byte of [ 1, 2 ]) {
      fs.writeFileSync(input, Buffer.from([ byte ]));
      expectRun(process.execPath, args);
    }
    const text = fs.readFileSync(output, "utf8");
    assert.match(text, /0x02/); assert.doesNotMatch(text, /0x01/);
  });
});

test.describe("Native COMGR memory resources and scratch ownership", () => {
  const patch = fs.readFileSync(path.join(__dirname, "../runtime/rocm-comgr-resources.patch"), "utf8");
  const added = patch.split("\n").filter((line) => /^\+(?!\+)/.test(line)).map((line) => line.slice(1)).join("\n");
  sourceTests(added, [
    [ "the resource policy is opt-in and leaves shared Engineering defaults alone", [
      /option\(COMGR_EMBEDDED_RESOURCES [^\n]* OFF\)/,
      /\$<\$<BOOL:\$\{COMGR_EMBEDDED_RESOURCES\}>:COMGR_EMBEDDED_RESOURCES>/,
    ]],
    [ "native precompiled headers use one explicit reviewed Clang resource path", [
      /if\(COMGR_EMBEDDED_RESOURCES\)[\s\S]*NOT IS_ABSOLUTE "\$\{COMGR_OPENCL_C_HEADER\}"/,
      /set\(OPENCL_C_H "\$\{COMGR_OPENCL_C_HEADER\}"\)\nelseif\(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR\)/,
    ], /GLOB_RECURSE/ ],
    [ "provided sources and headers are owned by the existing compiler VFS", [
      /MemoryBuffer::getMemBufferCopy\(/,
      /stageInput\(Input, IncludeFilePath, UseVFS \? InMemoryFS.get\(\) : nullptr\)/,
      /stageInput\(Input, InputFilePath, UseVFS \? InMemoryFS.get\(\) : nullptr\)/,
    ]],
    [ "precompiled headers use the same VFS staging as source headers", [
      /stageInput\(Input, PrecompiledHeaderPath,\s*UseVFS \? InMemoryFS.get\(\) : nullptr\)/,
    ], /outputToFile\(Input, PrecompiledHeaderPath\)/ ],
    [ "forced embedded includes cannot be shadowed by a working-directory file", [
      /StringRef\(Argv\[I \+ 1\]\) == Header->Name/,
      /Argv\[I \+ 1\] = Saver.save\(StringRef\(FullPath\)\).data\(\)/,
      /Name.contains\('\\\\'\)/,
      /Part == "\.\."/,
    ]],
    [ "native compilation uses embedded device libraries and reports handled stream errors", [
      /const bool UseInstalledLibraries = false/,
      /OS.clear_error\(\)/,
      /Output->setName\("a.hsaco"\)/,
    ]],
  ]);
  const fixture = process.platform === "win32" ? null : suiteFixture("mom-comgr-scratch-", directory => {
    const start = added.indexOf("  std::error_code EC;"), end = added.indexOf("#else", start);
    assert.ok(start > 0 && end > start);
    fs.writeFileSync(path.join(directory, "comgr-scratch.inc"), added.slice(start, end));
    return buildCpp(path.join(directory, "scratch"), [ "-I", directory, native("comgr-scratch.cpp") ]);
  });
  for (const [ collisions, denied ] of [[ 0, 0 ], [ 1, 0 ], [ 15, 0 ], [ 16, 0 ], [ 0, 1 ], [ 1, 1 ]]) {
    test(`acquisition collisions=${collisions} denied=${denied} never transfers foreign-directory ownership`, {
      skip: process.platform === "win32" ? "requires a host C++ compiler" : false,
    }, () => {
      expectRun(fixture.executable, [ String(collisions), String(denied) ], { timeout: 5000 });
    });
  }
});

const sysroot = linuxSysrootRecord({ receiptSha256: linuxSysrootReceiptSha256 });
const archives = [ "libmom-sycl-static.a", "lib/libur_loader.a", "lib/libur_adapter_level_zero.a", "lib/libur_adapter_opencl.a", "lib/libze_loader.a", "deps/libhwloc.a",
  "lib/libOpenCL.a", "lib/libur_common.a" ];
const objects = [ "cuda-adapter.o", "level-zero-v2-adapter.o" ];
/** An original link edge shape, not a source or library registry used by production. */
function graph() {
  return [ "native-dpcpp-core:", "  input: CXX_EXECUTABLE_LINKER__native-dpcpp-core_Release",
    "    CMakeFiles/native-dpcpp-core.dir/source/native-dpcpp-static.cpp.o", "    CMakeFiles/native-dpcpp-core.dir/runtime/driver-library.cpp.o",
    "    | cuda-native/adapter.o", "    | level-zero-v2-native/adapter.o", ...archives.map(n => "    | " + n),
    "    || helper-not-a-link-input", "  outputs:", "    all", "" ].join("\n");
}

/** Synthetic bounded ELF/archives exercise admission, not a real SDK qualification. */
function fixture_1(t) {
  const root = tempDir(t, "mom-dpcpp-component-");
  const sdk = path.join(root, "sdk"), build = mkdir(path.join(sdk, "build")), target = sdk + ".component";
  const elf = Buffer.alloc(24); Buffer.from("7f454c460201", "hex").copy(elf); elf.writeUInt16LE(1, 16); elf.writeUInt16LE(62, 18);
  const put = (name, bytes) => writeFile(path.join(root, name), bytes);
  for (const name of archives) { put("sdk/build/" + name, "!<arch>\n"); }
  put("sdk/build/cuda-native/adapter.o", elf); put("sdk/build/level-zero-v2-native/adapter.o", elf);
  const ninja = put("ninja", "#!" + process.execPath + "\nprocess.stdout.write(" + JSON.stringify(graph()) + ");\n"); fs.chmodSync(ninja, 0o700);
  const archive = path.join(build, "libmom-sycl-static.a"), producer = path.join(sdk, "result.json");
  const runtime = captureRuntimeGraph(ninja, build, process.env);
  const record = { version: 1, target: "linux", runtime, buildOnly: true, executed: false, pins, archive, sha256: fileHash(archive), inputs: { [ninja]: fileHash(ninja) }, sysroot };
  fs.writeFileSync(producer, JSON.stringify(record));
  const exportIt = () => exportDpcppComponent(producer, ninja, target, { ...process.env, MOM_AOT_BUILD_ONLY: "1" });
  return { root, sdk, build, target, put, ninja, producer, record, exportIt };
}

/** Supply the public producer's evidence without invoking a compiler or executing a proof. */
function completedSdk(t) {
  const f = fixture_1(t), prepared = {}, patches = new Set();
  for (const [ name, component ] of Object.entries(sdkComponents("linux"))) {
    const root = mkdir(path.join(f.root, "sources", name));
    writeFile(path.join(root, "source.h"));
    prepared[name] = { ...component, root, files: sdkSourceFiles(root),
      patches: Object.fromEntries(component.patches.map(patch => {
        const file = path.join(repo, "runtime", patch);
        patches.add("runtime/" + patch);
        return [ file, fileHash(file) ];
      })) };
  }
  const sourcesFile = writeJson(path.join(f.root, "sources/sources.json"), {
      version: 2, target: "linux", status: "PASS", compiled: false, buildOnly: true, publicationQualified: false, prepared,
      recipe: sourceInputs(repo, [], [ "scripts/prepare-native-sdk-sources.js", "scripts/native-dpcpp-pins.js",
        "scripts/build-source-inputs.js", "scripts/build-environment.js", ...patches ]),
    }),
    roots = Object.fromEntries(Object.entries(prepared).map(([ name, row ]) => [ name, row.root ])),
    sdk = path.join(f.root, "compiler"), cuda = path.join(f.root, "cuda"), tools = { cmake: f.put("cmake", "tool"), ninja: f.ninja },
    plan = linuxStaticSdkPlan(roots, sdk, cuda, f.sdk, tools, 4);
  for (const name of [ "bin/clang", "bin/clang++", "include/sycl/sycl.hpp" ]) { writeFile(path.join(sdk, name)); }
  writeFile(path.join(sdk, ".mom-toolchain-sha256"), pins.sdk + "\n");
  for (const name of [ "cuda.h", "nvml.h" ]) { writeFile(path.join(cuda, "include", name)); }
  mkdir(path.join(f.sdk, "hwloc"));
  for (const name of [ "configure", "build", "dependencies" ]) { writeFile(path.join(f.sdk, name + ".log")); }
  const artifacts = staticProofs(f.build, auditArtifactNames(true, true, true)),
    common = { sourcesFile, inputs: linuxStaticInputs(sourcesFile, fileHash(sourcesFile), sdk, tools),
      headers: linuxSdkHeaders(sdk, cuda), recipe: linuxStaticSdkRecipe(), hostCompilers: plan.hostCompilers,
      compilerVersions: Object.fromEntries(Object.values(plan.hostCompilers).map(file =>
        [ file, `clang version 23.0.0git (https://github.com/intel/llvm ${pins.source})\n` ])) },
    dependency = writeFile(path.join(f.build, "generated.h")),
    before = writeJson(path.join(f.sdk, "before.json"), { ...common, compilerEnvironment: plan.compilerEnvironment,
      configure: plan.configure, compile: plan.compile });
  writeJson(f.producer, { ...f.record, ...common, audit: { artifacts }, dependencies: { [dependency]: fileHash(dependency) },
    publicationQualified: false, scope: "Original full Linux SYCL/UR/static loader sources; no GPU, runtime, mining or publication qualification" });
  f.exportIt();
  return { ...f, before, dependency, audit: jobs => auditLinuxStaticSdk(sourcesFile, sdk, cuda, f.sdk, tools, jobs) };
}

test.describe("Actual original Ninja runtime graph selection", () => {
  test("archive membership comes from the link edge in its original order", () => {
    assert.deepEqual(dpcppRuntimeGraph(graph(), "/build").archives, archives.map(n => path.join("/build", n)));
  });
  test("only the two isolated driver adapters become SDK objects", () => {
    assert.deepEqual(Object.keys(dpcppRuntimeGraph(graph(), "/build").objects).sort(), [ ...objects ].sort());
  });
  test("order-only targets cannot smuggle another archive into the SDK", () => {
    const r = dpcppRuntimeGraph(graph().replace("helper-not-a-link-input", "lib/not-a-real-input.a"), "/build");
    assert.equal(r.archives.length, archives.length);
  });
  const insert = input => graph().replace("  outputs:", "    " + input + "\n  outputs:");
  const invalid = (text, pattern) => assert.throws(() => dpcppRuntimeGraph(text, "/build"), pattern);
  testRows("unknown link edges and extra graph outputs fail closed",
    [[ "Release", "Debug" ], [ "    all", "    unexpected" ], [ "native-dpcpp-core:", "other:" ]],
    ([ key, replacement ]) => invalid(graph().replace(key, replacement)));
  testRows("missing CUDA, OpenCL or either Level Zero adapter cannot narrow the runtime silently",
    [ "lib/libOpenCL.a", "cuda-native/adapter.o", "level-zero-v2-native/adapter.o",
      "lib/libur_adapter_opencl.a", "lib/libur_adapter_level_zero.a" ],
    (name) => invalid(graph().replace("    | " + name + "\n", ""), /Incomplete/));
  testCases([
    [ "duplicate names and extra executable fixture objects are rejected", "| other/libhwloc.a", "injected.o", "/external/compiler.o", "| cuda-native/adapter.o" ],
    [ "traversal, unexpected external inputs and escaped shell fragments are not interpreted",
      "| ../outside.a", "| /outside/lib.a", "| lib/evil\\name.a", "| lib/name.a;execute" ],
  ], (_t, ...inputs) => {
    for (const input of inputs) { invalid(insert(input)); }
  });
  test("metadata limits apply before graph allocation or filesystem lookup", () => {
    assert.throws(() => dpcppRuntimeGraph("x".repeat(65537), "/build"), /bounded/);
    assert.throws(() => dpcppRuntimeGraph(graph(), "relative"), /bounded/);
  });
});

test.describe("Self-contained static DPC++ component transport", { skip: process.platform !== "linux" }, () => {
  fixtureTest("CI checks its job count and a local resume reuses the original compile plan", completedSdk, (f) => {
    assert.deepEqual(f.audit(4), f.audit());
    assert.throws(() => f.audit(2), /does not bind/);
    editJson(f.before, row => { row.compile.push("--unexpected"); });
    assert.throws(() => f.audit(), /does not bind/);
  });
  fixtureTest("readmission rechecks the dependency bytes and the installed component's producer pin", completedSdk, (f) => {
    writeFile(f.dependency, "modified");
    assert.throws(() => f.audit(), /dependency inputs changed/);
    writeFile(f.dependency);
    editJson(path.join(f.target, "component.json"), row => { row.producer.sha256 = "0".repeat(64); });
    assert.throws(() => f.audit(), /Invalid complete DPC\+\+ component receipt/);
  });
  testRows("warm admission rejects reordered or omitted archives even with a consistent component manifest", [ false, true ], (omit, t) => {
    const f = completedSdk(t);
    editJson(path.join(f.target, "component.json"), row => {
      const name = "lib/libur_common.a", entry = "    | " + name + "\n";
      row.graph = row.graph.replace(entry, "");
      assert.equal(row.libraries.pop(), name);
      if (omit) {
        fs.unlinkSync(path.join(f.target, name));
        delete row.files[name];
      } else {
        row.graph = row.graph.replace("    | lib/libOpenCL.a", entry + "    | lib/libOpenCL.a");
        row.libraries.splice(-1, 0, name);
      }
    });
    assert.throws(() => f.audit(), /runtime graph differs from its producer/);
  });
  test("the exporter copies only runtime archives/helpers and the consumer resolves exact paths", t => {
    const f = fixture_1(t), r = f.exportIt();
    assert.deepEqual(r.sdkObjects.map(row => row.object).sort(), objects.map(name => path.join(f.target, "objects", name)).sort());
    assert.equal(Object.keys(r.files).length, archives.length + objects.length + 1);
    assert.equal(r.links[0], "-Wl,--whole-archive"); assert.equal(r.links[1], path.join(f.target, "lib/libmom-sycl-static.a"));
    assert.deepEqual(fs.readdirSync(f.target).sort(), [ "component.json", "lib", "objects" ]);
  });
  test("the installed component is independent of its original SDK path", t => {
    const f = staged(t); fs.renameSync(f.sdk, path.join(f.root, "original-sdk-away"));
    assert.equal(dpcppComponentInputs(f.target).sdkObjects.length, objects.length);
  });
  fixtureTest("the release linker consumes the component and fingerprints every installed input", staged, (f) => {
    const sdk = { version: 1, cpu: {}, gpu: {},
      controller: { source: f.root, build: f.root, openssl: f.root, io: f.root, cc: process.execPath, nvml: f.put("nvml.h", "fixture") },
      sdk: { cxx: process.execPath, defaultCompiler: "oneapi", flags: [], links: [],
        libraries: [], sdkObjects: [], dpcppComponent: f.target }};
    const before = JSON.stringify(sdk), result = nativeSdkLinkInputs(sdk);
    assert.equal(result.sdkObjects.length, objects.length); assert.equal(result.links[1], path.join(f.target, "lib/libmom-sycl-static.a"));
    assert.ok(result.hashes[path.join(f.target, "component.json")]); for (const row of result.sdkObjects) { assert.ok(result.hashes[row.object]); }
    assert.equal(JSON.stringify(sdk), before);
    sdk.sdk.links.push(path.join(f.build, "lib/libur_loader.a"));
    assert.throws(() => nativeSdkLinkInputs(sdk), /Do not mix/);
  });
  test("a mismatched Ninja is rejected before it can touch the old build log", t => {
    const f = fixture_1(t); fs.appendFileSync(f.ninja, "throw Error('must not run');\n"); assert.throws(f.exportIt, /matching Ninja identity/); assert.equal(fs.existsSync(f.target), false);
  });
  test("completed exports are never overwritten", t => {
    const f = staged(t); assert.throws(f.exportIt, /must be new/);
  });
  function staged(t) {
    const f = fixture_1(t);
    f.exportIt();
    return { ...f, receipt: path.join(f.target, "component.json") };
  }
  rejectChanges(staged, f => dpcppComponentInputs(f.target), [
    [ "changed staged static library bytes fail admission", /bytes\/type changed/,
      f => fs.appendFileSync(path.join(f.target, "lib/libur_loader.a"), "changed") ],
    [ "staged symlinks cannot redirect static SDK inputs", /bytes\/type changed/, f => {
      const file = path.join(f.target, "objects/cuda-adapter.o");
      fs.unlinkSync(file);
      fs.symlinkSync(path.join(f.build, "cuda-native/adapter.o"), file);
    } ],
    [ "unrecorded staged files cannot become hidden linker inputs", /Unrecorded/,
      f => fs.writeFileSync(path.join(f.target, "lib/extra.a"), "!<arch>\n") ],
    [ "wrong target/pins cannot certify another runtime cohort", /receipt/,
      f => editJson(f.receipt, r => { r.pins.source = "0".repeat(40); }) ],
    [ "a malicious receipt cannot add another object role", /membership/,
      f => editJson(f.receipt, r => { r.files["objects/extra.o"] = "0".repeat(64); }) ],
    [ "zero-copy-looking shared libraries cannot masquerade as static archives", /bytes\/type changed/, f => {
      const name = "lib/libur_loader.a", file = writeFile(path.join(f.target, name), "!<thin>\n");
      editJson(f.receipt, r => { r.files[name] = fileHash(file); });
    } ],
  ]);
});

const roots = Object.fromEntries([ "dpcpp", "emhash", "umf", "levelZero", "computeHeaders", "hwloc", "openclLoader", "openclHeaders" ].map(n => [ n, "/source/" + n ]));
const tools = { cmake: "/tools/cmake", ninja: "/tools/ninja" };
const plan = () => linuxStaticSdkPlan(roots, "/sdk/dpcpp", "/sdk/cuda", "/new/linux-sdk", tools, 2);

test.describe("Original Linux static SYCL SDK production", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  test("the producer reuses the existing CMake graph rather than another runtime registry", () => {
    const p = plan(); assert.ok(p.configure.includes(path.resolve(__dirname, "native/dpcpp-static")));
    assert.ok(p.compile.includes("native-dpcpp-core")); assert.deepEqual(p.compile.slice(-5), [ "--parallel", "2", "--", "-k", "0" ]);
  });
  test("all adapter sources, loaders and headers are explicit", () => {
    const p = plan(); assertRows([ "dpcpp", "emhash", "umf", "levelZero", "computeHeaders", "openclLoader", "openclHeaders" ], (key) =>
      assert.ok(p.configure.some(arg => arg.endsWith("=" + roots[key])), key));
    assert.doesNotMatch(p.configure.join(" "), /-DMOM_DPCPP_JIT_/);
    assert.ok(p.configure.includes("-DMOM_DPCPP_CUDA_SDK=/sdk/cuda"));
  });
  test("the static runtime builds with the SYCL compiler extension disabled", () => {
    const cmake = fs.readFileSync(path.resolve(__dirname, "native/dpcpp-static/CMakeLists.txt"), "utf8");
    assert.match(cmake, /^set\(SYCL_ENABLE_EXTENSION_JIT OFF\)$/m);
    assert.doesNotMatch(cmake, /MOM_DPCPP_JIT_|SYCL_EXT_JIT_ENABLE|sycl-jit/);
  });
  test("mutable autotools hwloc configuration is confined to a private output snapshot", () => {
    assert.ok(plan().configure.includes("-DMOM_DPCPP_HWLOC=/new/linux-sdk/hwloc"));
    assert.ok(!plan().configure.some(arg => arg.endsWith("=" + roots["hwloc"])));
  });
  test("the compiler and build runner are selected literally, never through a shell", () => {
    const p = plan(); assert.ok(p.configure.includes("-DCMAKE_CXX_COMPILER=/sdk/dpcpp/bin/clang++"));
    assert.ok(p.configure.includes("-DCMAKE_MAKE_PROGRAM=/tools/ninja")); assert.equal(p.configure[0], tools.cmake);
  });
  test("explicit host compilers do not replace the pinned device SDK", () => {
    const p = linuxStaticSdkPlan(roots, "/sdk/dpcpp", "/sdk/cuda", "/new/linux-sdk",
      { ...tools, cc: "/intel/icx", cxx: "/intel/icpx" }, 2);
    assertIncludes(p.configure, [ "-DCMAKE_C_COMPILER=/intel/icx", "-DCMAKE_CXX_COMPILER=/intel/icpx", "-DMOM_DPCPP_SDK=/sdk/dpcpp" ]);
    assert.deepEqual(p.hostCompilers, { cc: "/intel/icx", cxx: "/intel/icpx" });
  });
  testRows("host compiler overrides must be paired absolute literals",
    () => [{ ...tools, cc: "/intel/icx" }, { ...tools, cxx: "/intel/icpx" },
      { ...tools, cc: "icx", cxx: "/intel/icpx" }, { ...tools, cc: "/intel/icx;other", cxx: "/intel/icpx" }],
    (selected) => assert.throws(() => linuxStaticSdkPlan(roots, "/sdk", "/cuda", "/new", selected, 2)));
  testThrows("host compiler inputs cannot be inside the output tree",
    () => linuxStaticSdkPlan(roots, "/sdk", "/cuda", "/new",
      { ...tools, cc: "/new/icx", cxx: "/intel/icpx" }, 2), /overlaps/);
  test("nested hwloc Autoconf uses shared safe names while CMake keeps absolute compilers", () => {
    const cc = "/Intel install/icx", cxx = "/Intel's install/icpx";
    const p = linuxStaticSdkPlan(roots, "/sdk", "/cuda", "/new", { ...tools, cc, cxx }, 2);
    assert.deepEqual(p.compilerEnvironment, { CC: "icx", CXX: "icpx" });
    assert.ok(p.configure.includes("-DCMAKE_C_COMPILER=" + cc)); assert.ok(p.configure.includes("-DCMAKE_CXX_COMPILER=" + cxx));
    assert.deepEqual(plan().compilerEnvironment, { CC: "clang", CXX: "clang++" });
  });
  test("DPC++ producer recipe binds the shared host compiler environment", () => {
    const { graph } = linuxStaticSdkRecipe();
    for (const file of [ "scripts/build-native-sycl-sdk.js", "scripts/build-native-release.js", "scripts/native-sycl-inputs.js",
      "scripts/native-jit-link.js", "scripts/build-native-comgr-sdk.js" ]) { assert.ok(Object.hasOwn(graph, file), file); }
  });
  test("relative roots, CMake interpolation, missing profiles and invalid job counts fail closed", () => {
    for (const jobs of [ 0, 17, NaN, 1.5 ]) { assert.throws(() => linuxStaticSdkPlan(roots, "/sdk", "/cuda", "/new", tools, jobs), /explicit tools/); }
    for (const root of [ "relative", "/sdk;other", "/sdk$ENV{PATH}" ]) { assert.throws(() => linuxStaticSdkPlan(roots, root, "/cuda", "/new", tools, 2), /explicit tools/); }
    const missing = { ...roots }; delete missing["umf"]; assert.throws(() => linuxStaticSdkPlan(missing, "/sdk", "/cuda", "/new", tools, 2));
  });
  testRejections("output cannot replace, contain or enter any selected input",
    output => linuxStaticSdkPlan(roots, "/sdk/dpcpp", "/sdk/cuda", output, tools, 2),
    [ "/source", "/source/umf", "/source/umf/build", "/sdk/cuda", "/sdk/dpcpp/new", "/tools" ], /overlaps/);
  testThrows("SDK compilation cannot start without the explicit build-only boundary",
    () => buildLinuxStaticSdk("/missing", "/sdk", "/cuda", "/new", tools, 2, {}), /MOM_AOT_BUILD_ONLY/);
  test("shared realpath admission catches output aliases into original source roots", { skip: process.platform === "win32" }, t => {
    const base = tempDir(t, "mom-dpcpp-sdk-"), source = path.join(base, "source"), alias = path.join(base, "alias"); fs.mkdirSync(source); fs.symlinkSync(source, alias);
    const selected = Object.fromEntries(Object.keys(roots).map(key => [ key, source ]));
    assert.throws(() => validateSourceRoots(selected, path.join(alias, "build")), /overlaps/);
    assert.equal(fs.existsSync(path.join(source, "build")), false);
  });
  testRejections("stale or unknown Ninja records cannot certify compiler dependencies",
    text => linuxSdkDependencies(text, "/build"),
    [ "", "a.o: #deps 1, deps mtime 1 (STALE)\n    /a.h\n", "a.o: #deps 1, deps mtime 1 (VALID)\nnot-a-header\n", "    /a.h\n" ], /SDK dependenc/);
  test("Ninja dependency paths preserve spaces, resolve relative entries and deduplicate", () => {
    const s = "first.o: #deps 2, deps mtime 123 (VALID)\n    /source/a b.h\n    generated.h\n\nsecond.o: #deps 1, deps mtime 456 (VALID)\n    /source/a b.h\n";
    assert.deepEqual(linuxSdkDependencies(s, "/build"), [ "/source/a b.h", "/build/generated.h" ]);
  });
  testThrows("control characters in Ninja inputs are rejected before filesystem access",
    () => linuxSdkDependencies("a.o: #deps 1, deps mtime 1 (VALID)\n    /a\x00b.h\n", "/build"), /SDK dependency record/);
  test("missing original NVML headers fail admission before compiler configuration", t => {
    const base = tempDir(t, "mom-dpcpp-sdk-"), sdk = path.join(base, "sdk"), cuda = path.join(base, "cuda");
    writeFile(path.join(sdk, "include/sycl/sycl.hpp"), "sycl");
    writeFile(path.join(cuda, "include/cuda.h"), "cuda");
    assert.throws(() => linuxSdkHeaders(sdk, cuda), /original header: .*nvml\.h/);
    fs.writeFileSync(path.join(cuda, "include/nvml.h"), "nvml"); assert.equal(linuxSdkHeaders(sdk, cuda).length, 2);
  });
});

test.describe("Linux static SDK audit", { skip: process.platform !== "linux" }, () => {
  test("every static adapter proof must appear once at its original path with unchanged bytes", t => {
    const build = tempDir(t, "mom-static-proofs-"), names = [ "native-dpcpp-core", "native-static-adapter-selection",
      "native-umf-static", "native-level-zero-driver", "native-opencl-binding-static", "native-opencl-binding-dynamic", "native-opencl-driver" ];
    assert.deepEqual(auditArtifactNames(true, true, true).sort(), [ ...names ].sort());
    const rows = staticProofs(build, names);
    verifyStaticArtifacts(rows, build);
    const check = first => verifyStaticArtifacts([ first, ...rows.slice(1) ], build);
    assert.throws(() => verifyStaticArtifacts(rows.slice(1), build), /incomplete or changed/);
    assert.throws(() => check(rows[1]), /incomplete or changed/);
    assert.throws(() => check({ ...rows[0], bytes: rows[0].bytes + 1 }), /incomplete or changed/);
    const alias = path.join(build, "alias");
    fs.linkSync(rows[0].executable, alias);
    assert.throws(() => check({ ...rows[0], executable: alias }), /incomplete or changed/);
    assert.throws(() => check(rows[0]), /canonical regular file/);
    fs.unlinkSync(alias);
    writeFile(rows[0].executable, "x".repeat(rows[0].bytes));
    assert.throws(() => check(rows[0]), /incomplete or changed/);
  });

  test("dependency admission rejects malformed or redirected records and rehashes every file", t => {
    const build = tempDir(t, "mom-static-deps-"), file = writeFile(path.join(build, "input.h"), "header"),
      hash = fileHash(file), dependencies = { [file]: hash };
    assert.deepEqual(verifyStaticDependencies(dependencies), dependencies);
    assertThrowsEach(verifyStaticDependencies, [ null, [], {}, { "input.h": hash }, { [build + "/./input.h"]: hash }, { [file]: "bad" }],
      /dependencies|dependency map/);
    writeFile(file, "forged");
    assert.throws(() => verifyStaticDependencies(dependencies), /dependency inputs changed/);
  });
});

const patch = read("runtime/dpcpp-static-opencl.patch");

test.describe("Static OpenCL original-source admission", () => {
  // These are CMake inputs: forward slashes are required on either build host.
  const env = { MOM_AOT_DPCPP_OPENCL_SOURCE: path.resolve("/loader").replace(/\\/g, "/"),
    MOM_AOT_DPCPP_OPENCL_HEADERS: path.resolve("/headers").replace(/\\/g, "/") };
  test("OpenCL is not enabled implicitly", () => { assert.equal(openclInputs({}), null); });
  test("both pinned source roots are explicit", () => {
    assert.deepEqual(openclInputs(env), { openclLoader: env.MOM_AOT_DPCPP_OPENCL_SOURCE, openclHeaders: env.MOM_AOT_DPCPP_OPENCL_HEADERS });
  });
  for (const key of Object.keys(env)) {
    test(`missing ${key} cannot select an installed shared library`, () => { assert.throws(() => openclInputs({ ...env, [key]: undefined }), /both absolute/); });
    for (const value of [ "", "relative", "/a;other", "/a\n", '/a"other', "/a$other" ]) {
      test(`${key} rejects ${JSON.stringify(value)} before CMake access`, () => { assert.throws(() => openclInputs({ ...env, [key]: value }), /both absolute/); });
    }
  }
  test("the original loader and headers are revision-pinned independently", () => {
    for (const pin of [ pins.openclLoader, pins.openclHeaders ]) { assert.match(pin, /^[0-9a-f]{40}$/); }
    assert.notEqual(pins.openclLoader, pins.openclHeaders);
  });
});

test.describe("Static OpenCL linked registry and lifetime", { skip: process.platform === "win32" }, () => {
  const files = suiteFixture("mom-opencl-registry-", root => {
    const source = patchSource(patch, "unified-runtime/source/adapters/opencl/ocl_dynamic_lib.cpp");
    const registry = extractBetween(source, "namespace ocl {", "static void *OCLLibHandle");
    fs.writeFileSync(path.join(root, "registry.inc"), registry + "\n#endif\n}\n");
    fs.writeFileSync(path.join(root, "ocl_functions.def"), "OCL_FUNC(required)\nOCL_OPTIONAL_FUNC(optional)\n");
    fs.writeFileSync(path.join(root, "probe.cpp"), "#include <cstdint>\n#include <cassert>\n" +
      "static uint64_t required(unsigned a,uint64_t b){return a+b;}\n" +
      "static const char* optional(const char* p){return p;}\n" +
      '#define UR_STATIC_OPENCL_ICD\n#include "registry.inc"\n' +
      "int main(){for(unsigned i=0;i<16;++i){assert(ocl::loadOCLLibrary());" +
      "assert(ocl::required_ptr==&required&&ocl::optional_ptr==&optional);" +
      "assert(ocl::required_ptr(7,0x100000003ULL)==0x10000000aULL);" +
      'const char* value="identity";assert(ocl::optional_ptr(value)==value);' +
      "ocl::unloadOCLLibrary();assert(ocl::required_ptr==&required&&ocl::optional_ptr==&optional);}}\n");
    buildCpp(path.join(root, "probe"), [ path.join(root, "probe.cpp") ]);
    fs.mkdirSync(path.join(root, "CL"));
    fs.writeFileSync(path.join(root, "CL/cl.h"), "#pragma once\ntypedef unsigned cl_uint;\ntypedef struct _cl_platform_id* cl_platform_id;\nextern \"C\" int clGetPlatformIDs(cl_uint,cl_platform_id*,cl_uint*);\n");
    fs.writeFileSync(path.join(root, "CL/cl_ext.h"), "#define CL_PLATFORM_NOT_FOUND_KHR -1001\n");
    return buildCpp(path.join(root, "binding-control"),
      [ "-DMOM_NATIVE_OPENCL_LINKED", "-I", root, path.join(__dirname, "logic/opencl-binding-control.cpp") ]);
  });
  test("the actual linked storage uses original SDK types, forwards wide values and outlives adapter cleanup", () => {
    expectRun(path.join(files.directory, "probe"), [], { timeout: 5000, stdout: "" });
  });
  sourceTests(patch, [
    [ "native pointer definitions reuse the entire original required/optional registry",
      [ /decltype\(::name\) \*name##_ptr = &::name/, /OCL_OPTIONAL_FUNC\(name\) OCL_FUNC\(name\)/, /#include "ocl_functions\.def"/ ]],
    [ "normal upstream dynamic loading remains behind an off-by-default opt-in",
      [ /option\(UR_STATIC_OPENCL_ICD [^\n]* OFF\)/, /#else\n static void \*OCLLibHandle = nullptr/ ]],
    [ "native mode links the original ICD target, not an application library path",
      [ /target_link_libraries\(\$\{TARGET_NAME\} PRIVATE OpenCL\)/, /requires the static adapter/ ]],
  ]);
  testCases([
    [ "binding-only mode never queries an installed driver", "bindings" ],
    [ "an unbound original probe fails before any driver query", "negative" ],
    [ "the ordinary probe retains its platform checks", "platforms" ],
  ], (_t, mode) => expectRun(files.executable, [ mode ], { timeout: 5000 }));
});

test.describe("Static OpenCL full proof boundaries", () => {
  const cmake = read("tests/native/dpcpp-static/CMakeLists.txt"), fixture = read("tests/reference/native-dpcpp-static.cpp");
  testRows("the upstream ICD is explicitly static and optional plugin layers are disabled",
    [ "OPENCL_ICD_LOADER_BUILD_SHARED_LIBS", "ENABLE_OPENCL_LAYERS", "ENABLE_OPENCL_LAYERINFO" ],
    (option) => assert.match(cmake, new RegExp(`set\\(${option} OFF CACHE BOOL`)));
  test("absence of devices cannot hide an unbound static entrypoint", () => {
    assert.match(fixture, /ocl::clGetPlatformIDs_ptr != &::clGetPlatformIDs/);
    assertMatches(fixture, [ /ocl::unloadOCLLibrary\(\)/, /opencl\.Adapter\.pfnGet\(0, nullptr, &adapters\)/ ]);
  });
  test("a loader spy exercises the original ICD path without loading a GPU driver", () => {
    assert.match(cmake, /add_executable\(native-opencl-driver/);
    assertMatches(cmake, [ /target_link_libraries\(native-opencl-driver PRIVATE OpenCL/, /MOM_TEST_KHRONOS_ICD/ ]);
    const spy = read("tests/native/driver-library.cpp");
    assertMatches(spy, [ /void\* result = khrIcdOsLibraryLoad\(name\)/, /__real_dlopen\(const char\* name, int flags\)/ ]);
  });
  test("the same original SYCL host and explicit original ICD sources remain in the graph", () => {
    assert.match(cmake, /add_subdirectory\("\$\{MOM_DPCPP_OPENCL_SOURCE\}" opencl-icd-loader\)/);
    assert.match(cmake, /\$<TARGET_OBJECTS:sycl_object>/);
  });
  test("an unused OpenCL provider stub cannot replace Level Zero's real error translator", () => {
    assert.match(patch, /#ifndef UR_STATIC_OPENCL_ICD\n\+\/\/ OpenCL does not use UMF providers yet/);
    assert.match(fixture, /umf::getProviderNativeError\("Level Zero", UR_RESULT_ERROR_OUT_OF_HOST_MEMORY\)/);
    assert.doesNotMatch(patch, /^diff --git .*adapters\/level_zero\//m);
  });
  test("build inputs cannot implicitly run GPU work or enable OpenCL in normal commands", () => {
    for (const name of [ "scripts/dev.js", "scripts/build-release.js" ]) { assert.doesNotMatch(read(name), /native-dpcpp-pins/); }
    assert.match(read("scripts/native-dpcpp-pins.js"), /MOM_AOT_BUILD_ONLY/);
  });
  test("Windows validates the actual adapter archive, not a second copy of its binding source", () => {
    const windows = cmake.slice(cmake.indexOf("add_custom_target(mom-static-dpcpp-libs"), cmake.indexOf("# Linux fixtures below"));
    assert.match(windows, /target_link_libraries\(native-opencl-binding-static PRIVATE ur_adapter_opencl OpenCL\)/);
    assert.match(windows, /add_dependencies\(mom-static-dpcpp-libs native-opencl-binding-static\)/);
    assert.doesNotMatch(windows, /ocl_dynamic_lib\.cpp/);
  });
  test("the Windows archive control checks pointers without querying a GPU driver", () => {
    const source = read("tests/reference/native-opencl-binding.cpp");
    assert.match(source, /strcmp\(argv\[1\], "--bindings-only"\)/);
    assert.match(source, /\(required \|\| bindingsOnly\) && \(!loaded \|\| !bound\)/);
    assert.match(source, /if \(!bindingsOnly\) \{\s+cl_uint count/);
  });
  test("the Windows static ICD omits only its separate DLL version resource", () => {
    assert.match(cmake, /get_target_property\(opencl_sources OpenCL SOURCES\)/);
    assert.match(cmake, /list\(FILTER opencl_sources EXCLUDE REGEX "\(\^\|\/\)loader\/windows\/OpenCL\\\\\.rc\$"\)/);
    assert.match(cmake, /set_property\(TARGET OpenCL PROPERTY SOURCES "\$\{opencl_sources\}"\)/);
  });
  test("every present Windows adapter shares the static application CRT", () => {
    assert.match(cmake, /foreach\(target ur_loader ur_common ur_adapter_opencl ur_adapter_cuda ur_adapter_level_zero ur_adapter_level_zero_v2\)/);
    assert.match(cmake, /if\(TARGET \$\{target\}\)\s+set_property\(TARGET \$\{target\} PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded\)/);
  });
});
