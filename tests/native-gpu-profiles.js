"use strict";

const { assert, fs, path, test, spawnSync, expectRun, patchSource, read, suiteFixture, plainTempDir, runFixture,
  testRejections, writeFile, writeFiles, repo: repo_3, assertRows, buildCpp, cxx, hostSuite, native, testCases,
  testValue, cppWarnings, describe, assertMatches, tempDir, acppHarness, runAcpp, fixtureTests, assertProperties,
  assertThrowsEach, directoryTest, mkdir, runNode, suiteBinary, testRows, writeArchive, selector, deviceHelper,
  runSelector, fixtureTest } = require("./common/host-test");
const { acppGpuProfiles, gpuProfileBuildOrder, gpuProfilesSorted, fileHash, sourceInputs,
  writeJsonExclusive } = require("../scripts/build-source-inputs");
const { gpuDeclarations, gpuTable, gpuForwards } = require("../scripts/native-compiler-isolation");
const { gpuProfile, dpcppGpuFlags } = require("../scripts/native-gpu-build");
const { prepareSdkSources, verifyPreparedSdkSources, validateSourceRoots, sdkSourceFiles, sdkSourceEnvironment,
  sdkPatchScope } = require("../scripts/prepare-native-sdk-sources");
const { syclRevision, rocmInputs } = require("../scripts/native-sycl-inputs");
const { lldInputs } = require("../scripts/native-jit-link");
const { nativeJitCacheTag, nativeJitCacheHeader, admittedJitCacheTag } = require("../scripts/native-hcf");
const { deviceLinkArgs } = require("../scripts/build-native-gpu");
const { nvmlMetadataInput } = require("../scripts/build-native-application");

const repo = path.resolve(__dirname, "..");

test("GPU build order and sorted inventory are distinct", () => {
  assert.deepEqual(gpuProfileBuildOrder, [ "oneapi", "dpcpp", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]);
  assert.deepEqual(gpuProfilesSorted, [ "acpp-cuda", "acpp-hip", "dpcpp", "dpcpp-opencl", "oneapi" ]);
  assert.deepEqual(acppGpuProfiles, [ "acpp-cuda", "acpp-hip" ]);
});

test("the shared profile set matches documented artifacts and runtime factory declarations", () => {
  const gpuConfig = fs.readFileSync(path.join(repo, "GPU-CONFIG.md"), "utf8"),
    table = gpuConfig.split("## Compiler artifacts")[1]?.split("\n## ")[0] || "",
    rows = table.split("\n").filter(line => line.startsWith("|")).slice(2);
  assert.deepEqual(rows.map(line => line.split("|").slice(1, -1).map(cell => cell.trim())),
    gpuProfileBuildOrder.map(key => [ key, key + "/mom.node", key + "/mom.node" ]));
  const dispatch = fs.readFileSync(path.join(repo, "runtime/gpu-dispatch.cpp"), "utf8"),
    declaredProfiles =
      [ ...dispatch.matchAll(/\bextern "C"\s+const mom::runtime::GpuTable\*\s+mom_native_gpu_([a-z][a-z0-9_]*)\(\);/g) ]
        .map(row => String(row[1]).replaceAll("_", "-")).sort(),
    branches = dispatch.split(/std::strcmp\(key,\s*"([a-z][a-z0-9-]*)"\)\s*==\s*0/);
  assert.deepEqual(declaredProfiles, gpuProfilesSorted);
  const selected = [];
  for (let i = 1; i < branches.length; i += 2) {
    const key = branches[i], factory = branches[i + 1]?.match(/table\s*=\s*mom_native_gpu_(\w+)\(\);/)?.[1];
    assert.ok(key);
    selected.push(key);
    assert.equal(factory, key.replaceAll("-", "_"), key);
  }
  assert.deepEqual(selected.sort(), gpuProfilesSorted);
});

const llvm = "/usr/lib/llvm-21/bin", patch = read("runtime/adaptivecpp-jit.patch");
const block = name => patchSource(patch, name, { context: false });

test.describe("Native Windows ELF and PTX symbol identity", { skip: process.platform !== "linux" || !fs.existsSync(path.join(llvm, "llvm-config")), timeout: 30000 }, () => {
  const options = { input: "", encoding: "utf8", timeout: 10000, maxBuffer: 2 << 20 };
  const files = suiteFixture("mom-gpu-symbols-", root => {
    const executable = path.join(root, "probe");
    const helper = block("include/hipSYCL/common/string_utils.hpp");
    const translator = block("src/compiler/llvm-to-backend/LLVMToBackend.cpp");
    const begin = translator.indexOf("  std::vector<std::pair<llvm::GlobalValue *, std::string>> names;"), end = translator.indexOf("\n}", begin);
    assert.ok(begin >= 0 && end > begin, "Compile the actual production rename body");
    const source = `#include <string>\n#include <string_view>\n#include <vector>\n#include <cstdio>\n#include <llvm/IR/Module.h>\n#include <llvm/IR/IRBuilder.h>\n#include <llvm/Support/raw_ostream.h>\nnamespace common {\n${helper}\n}\n
int main(int argc, char **argv) {
  if(argc != 2) return 2;
  std::string input{argv[1]};
  if(input.rfind("--", 0) != 0) {
    const auto result = common::device_symbol_name(input);
    std::fwrite(result.data(), 1, result.size(), stdout); return 0;
  }
  llvm::LLVMContext context; llvm::Module FlavoredModule("Windows GPU symbols", context);
  const auto kernelName = std::string{"?kernel@mom@@YAXXZ"};
  auto *type = llvm::FunctionType::get(llvm::Type::getVoidTy(context), false);
  auto *kernel = llvm::Function::Create(type, llvm::GlobalValue::ExternalLinkage, kernelName, FlavoredModule);
  kernel->setCallingConv(input.find("ptx") != std::string::npos ? llvm::CallingConv::PTX_Kernel : llvm::CallingConv::AMDGPU_KERNEL);
  llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", kernel)); builder.CreateRetVoid();
  auto *integer = llvm::Type::getInt32Ty(context);
  const auto reserved = common::device_symbol_name(kernelName);
  // Deliberately occupy the kernel's destination first: a one-pass rename auto-suffixes it.
  new llvm::GlobalVariable(FlavoredModule, integer, false, llvm::GlobalValue::ExternalLinkage,
    llvm::ConstantInt::get(integer, 1), reserved);
  new llvm::GlobalVariable(FlavoredModule, integer, false, llvm::GlobalValue::ExternalLinkage,
    llvm::ConstantInt::get(integer, 2), "?data@mom@@3HA");
  if(input.rfind("--after", 0) == 0) {\n${translator.slice(begin, end)}\n}
  FlavoredModule.print(llvm::outs(), nullptr); return 0;
}\n`;
    const file = path.join(root, "probe.cpp"); fs.writeFileSync(file, source);
    const flags = expectRun(path.join(llvm, "llvm-config"), [ "--cxxflags", "--ldflags", "--libs", "core", "--system-libs" ], options);
    expectRun(path.join(llvm, "clang++"), [ file, ...flags.stdout.trim().split(/\s+/), "-std=c++17", "-O1", "-o", executable ], options);
    return executable;
  });
  const expected = (name) => /[^A-Za-z0-9_.$]/.test(name) || name.startsWith("__acpp_elf_") ? "__acpp_elf_" + Buffer.from(name).toString("hex") : name;
  for (const name of [ "", "kernel", "_Z17ordinary_kernelv", "__acpp_sscp_kernel", "?kernel@mom@@YAXXZ", "?data@mom@@3HA", "?kernel", "x@y", "x@@y", "@", "__acpp_elf_", "__acpp_elf_3f6b65726e656c406d6f6d4040594158585a", "a.b_42", "kernel@\u00e9", "kernel-\u00e9", "$kernel", "9kernel" ]) {
    test("exact shared symbol encoding: " + JSON.stringify(name), () => {
      expectRun(files.executable, [ name ], { ...options, stdout: expected(name) });
    });
  }
  test("original Windows names fail ELF version parsing; production names link with exact identities", () => {
    for (const fixed of [ false, true ]) {
      const ir = expectRun(files.executable, [ fixed ? "--after" : "--before" ], options);
      const object = path.join(files.directory, fixed ? "after.o" : "before.o"), image = path.join(files.directory, fixed ? "after.hsaco" : "before.hsaco");
      expectRun(path.join(llvm, "llc"), [ "-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx900", "-filetype=obj", "-o", object, "-" ],
        { ...options, input: ir.stdout });
      const link = spawnSync(path.join(llvm, "ld.lld"), [ "-shared", "--no-undefined", object, "-o", image ], options);
      if (!fixed) { assert.notEqual(link.status, 0); assert.match(link.stderr, /has undefined version/); continue; }
      assert.equal(link.status, 0, link.error?.message || link.stderr);
      const kernel = expected("?kernel@mom@@YAXXZ"), reserved = expected(kernel);
      const symbols = expectRun(path.join(llvm, "llvm-nm"), [ "--defined-only", image ], options);
      for (const name of [ kernel, reserved, expected("?data@mom@@3HA") ]) { assert.ok(symbols.stdout.split("\n").some(line => line.endsWith(" " + name)), name); }
      assert.ok(!symbols.stdout.includes(kernel + ".1"), "No order-dependent LLVM rename suffix");
      const metadata = expectRun(path.join(llvm, "llvm-readobj"), [ "--notes", image ], options);
      assert.ok(metadata.stdout.includes(kernel + ".kd"), "AMDGPU metadata matches the runtime lookup");
    }
  });
  test("original MSVC names reproduce the PTX abort; production names emit exact kernel and data identities", () => {
    for (const fixed of [ false, true ]) {
      const ir = expectRun(files.executable, [ fixed ? "--after-ptx" : "--before-ptx" ], options);
      // The deliberately invalid baseline aborts LLVM: never generate a host core dump.
      const emit = spawnSync("/bin/sh", [ "-c", 'ulimit -c 0; exec "$@"', "llc", path.join(llvm, "llc"),
        "-mtriple=nvptx64-nvidia-cuda", "-mcpu=sm_80", "-filetype=asm", "-o", "-", "-" ], { ...options, input: ir.stdout });
      if (!fixed) { assert.equal(emit.error, undefined, "Baseline fails promptly, not by timeout"); assert.notEqual(emit.status, 0); assert.match(emit.stderr, /LLVM ERROR: Symbol name with unsupported characters/); continue; }
      assert.equal(emit.status, 0, emit.error?.message || emit.stderr);
      const kernel = expected("?kernel@mom@@YAXXZ");
      assert.ok(emit.stdout.includes(".entry " + kernel + "("), "PTX entry matches CUDA runtime lookup");
      for (const name of [ expected(kernel), expected("?data@mom@@3HA") ]) { assert.ok(emit.stdout.includes(" " + name + " ="), name); }
      assert.ok(!emit.stdout.includes(kernel + ".1"), "No order-dependent LLVM rename suffix");
    }
  });
  test("both final translators and SSCP lookups share one mapping without changing Engineering or cache identities", () => {
    for (const backend of [ "hip", "cuda" ]) {
      const queue = block(`src/runtime/${backend}/${backend}_queue.cpp`);
      assert.match(queue, /#if defined\(_WIN32\) && defined\(ACPP_STATIC_RUNTIME\)\n[\s\S]*common::device_symbol_name\(kernel_name\)/);
      assert.match(queue, /module, image_kernel_name, num_groups/);
    }
    for (const backend of [ "amdgpu", "ptx" ]) {
      const translator = block(`src/compiler/llvm-to-backend/${backend}/LLVMTo${backend === "amdgpu" ? "Amdgpu" : "Ptx"}.cpp`);
      assert.match(translator, /optimization\.run\(FlavoredModule, modules\);\n#ifdef _WIN32\n {2}normalizeWindowsDeviceSymbols\(FlavoredModule\);\n#endif/);
    }
    assert.equal((patch.match(/^\+.*common::device_symbol_name\(/gm) || []).length, 3);
  });
});

const original = read("sycl/lib.h");

test.describe("Native GPU table follows the maintained interface", () => {
  test("every original declaration produces one typed table field", () => {
    const { entries, header } = gpuTable(original, "mom_native_gpu_dpcpp");
    assert.equal(entries.length, 33);
    for (const { name } of entries) { assert.ok(header.includes(`decltype(&::${name}) ${name};`)); }
  });
  test("nested template commas do not split parameter names", () => {
    const [ entry ] = gpuDeclarations("MOM_SYCL_API std::map<std::string, std::string> query(const std::map<std::string, unsigned>& values, unsigned count);");
    assert.deepEqual(entry?.args, [ "values", "count" ]);
  });
  test("only the maintained nullptr default is removed from generated definitions", () => {
    const rows = gpuDeclarations(original), pearl = rows.find((row) => row.name === "pearlhash");
    assert.ok(pearl?.args.includes("base_target")); assert.doesNotMatch(pearl?.declaration || "", /nullptr|=/);
    assert.throws(() => gpuDeclarations("MOM_SYCL_API int bad(int value = 42);"), /default argument/);
  });
  test("the fixed jackpot array argument and empty noexcept cleanup retain their ABI", () => {
    const rows = gpuDeclarations(original);
    assert.deepEqual(rows.find((row) => row.name === "pearlhash_claim")?.args, [ "index", "jackpot", "adjustment_factor" ]);
    assert.equal(rows.find((row) => row.name === "sycl_cleanup")?.declaration, "void sycl_cleanup() noexcept");
  });
  test("added public entries are picked up without another function list", () => {
    assert.ok(gpuTable(original + "\nMOM_SYCL_API unsigned extra(unsigned value);\n", "mom_native_gpu_new").header.includes("decltype(&::extra) extra;"));
  });
  testRejections("missing and duplicated declarations fail before code generation",
    gpuDeclarations, () => [ "", "MOM_SYCL_API int missing()", original + "\nMOM_SYCL_API void sycl_cleanup() noexcept;" ],
    /Incomplete or duplicate/);
  testRejections("unnamed, function-pointer, expression and duplicate parameters are not guessed",
    source => gpuDeclarations("MOM_SYCL_API " + source + ";"), [
      "int bad(unsigned)", "int bad(void (*callback)())", "int bad(int* data[SIZE])", "int bad(unsigned value, int value)", "int bad(unsigned value,)",
    ], /unsupported|Unsupported|duplicate|Empty/);
  testRejections("unbalanced template types cannot produce a subtly different table",
    type => gpuDeclarations(`MOM_SYCL_API int bad(const ${type}& values);`),
    [ "std::map<int, int>>", "std::map<int, int" ], /Unbalanced|unsupported/);
  testRejections("factory identifiers cannot inject generated source or collide with arbitrary globals",
    name => gpuTable(original, name), () => [
      "factory", "mom_native_gpu_", "mom_native_gpu_bad;evil()", "mom_native_gpu_Upper", "mom_native_gpu_" + "x".repeat(33),
    ], /factory name/);
  test("one immutable function table has no runtime loader or device work", () => {
    const { definition } = gpuTable(original, "mom_native_gpu_dpcpp");
    assert.match(definition, /static const mom::runtime::GpuTable table/);
    assert.doesNotMatch(definition, /dlopen|LoadLibrary|new |getenv|sycl::|\.so|\.node/);
  });
});

test.describe("Generated native GPU table C++ ABI", { skip: process.platform === "win32" }, () => {
  test("scalar width, STL references/return, array/pointer output, exceptions and noexcept survive the typed factory", t => {
    const directory = plainTempDir(t, "mom-gpu-table-");
    const header = "#pragma once\n#include <cstdint>\n#include <string>\n#include <map>\n#define MOM_SYCL_API\n" +
      "MOM_SYCL_API uint64_t work(unsigned a, uint64_t b);\n" +
      "MOM_SYCL_API std::map<std::string, unsigned> query(const std::map<std::string, unsigned>& values);\n" +
      "MOM_SYCL_API const char* claim(uint8_t out[32], uint32_t* factor = nullptr);\n" +
      "MOM_SYCL_API void fail(const std::string& message);\nMOM_SYCL_API void cleanup() noexcept;\n";
    const bridge = gpuTable(header, "mom_native_gpu_fixture");
    writeFiles(directory, { "sycl/lib.h": header, "gpu-table.h": bridge.header });
    const factory = writeFile(path.join(directory, "factory.cpp"), bridge.definition);
    runFixture(directory, "fixture", '#include "gpu-table.h"\n#include <cassert>\n#include <cstring>\n' +
      "uint64_t work(unsigned a,uint64_t b){return a+b;}\nstd::map<std::string,unsigned> query(const std::map<std::string,unsigned>& v){return v;}\n" +
      'const char* claim(uint8_t out[32],uint32_t* factor){out[31]=37;if(factor)*factor=524288;return "proof";}\n' +
      "void fail(const std::string& message){throw message;}\nvoid cleanup() noexcept{}\n" +
      "int main(){auto table=mom_native_gpu_fixture();assert(table==mom_native_gpu_fixture());\n" +
      "assert(table->work(7,0x100000003ULL)==0x10000000aULL);\n" +
      'assert(table->query({{"value",37}}).at("value")==37);uint8_t bytes[32]{};uint32_t factor=0;\n' +
      'assert(std::strcmp(table->claim(bytes,&factor),"proof")==0&&factor==524288&&bytes[31]==37);\n' +
      'bool caught=false;try{table->fail("cross-boundary");}catch(const std::string& message){caught=message=="cross-boundary";}assert(caught);\n' +
      "static_assert(noexcept(table->cleanup()));table->cleanup();}\n",
    { flags: [ "-I", directory, factory ], timeout: 5000 });
  });
});

hostSuite("Native compiler graph dispatch and generated forwards", "mom-gpu-dispatch-", at => {
  const compile = { flags: [ "-std=c++20", "-O2", ...cppWarnings ]};
  test.before(() => {
    const header = "#pragma once\n#include <cstdint>\n#define MOM_SYCL_API\nMOM_SYCL_API uint64_t work(unsigned a, uint64_t b);\nMOM_SYCL_API void sycl_cleanup() noexcept;\n";
    writeFiles(at(), {
      "sycl/lib.h": header,
      "gpu-table.h": gpuTable(header, "mom_native_gpu_dpcpp").header,
      "forwards.cpp": gpuForwards(header),
    });
    for (const lane of [ "both", "acpp", "windows" ]) {
      buildCpp(at(lane), [
        "-pthread", "-I", at(), "-I", repo_3, '-DMOM_NATIVE_GPU_DEFAULT="acpp-hip"', "-DMOM_NATIVE_GPU_ACPP_HIP",
        ...(lane === "windows" ? [ "-D_WIN32" ] : []),
        ...(lane !== "acpp" ? [ "-DMOM_NATIVE_GPU_DPCPP", "-DMOM_NATIVE_GPU_ONEAPI", "-DMOM_NATIVE_GPU_DPCPP_OPENCL", "-DMOM_NATIVE_GPU_ACPP_CUDA" ] : []),
        path.join(repo_3, "runtime/gpu-dispatch.cpp"), at("forwards.cpp"), native("gpu-dispatch.cpp"),
      ], compile);
    }
  });
  function dispatch(lane, mode, env, status = 0) {
    return expectRun(at(lane), [ mode ], { status, timeout: 10000, env: { ...process.env, ...env }}).stdout;
  }
  function run(key, mode = "work", lane = "both", extra = {}) {
    return dispatch(lane, mode, { MOM_SYCL_COMPILER: key, MOM_TEST_NULL_FACTORY: undefined, ...extra });
  }
  test("a build-selected default works without an addon or compiler environment", () => { assert.match(run(undefined), /immutable route/); });
  test("an empty key uses only the explicit build default", () => { assert.match(run(""), /immutable route/); });
  for (const key of [ "dpcpp", "oneapi", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]) {
    test(`${key} selects its linked graph exactly once across concurrent entry`, () => { assert.match(run(key), /first-entry concurrency/); });
  }
  test("unused cleanup cannot initialize a compiler, even with an invalid key", () => { assert.equal(run("bad", "unused"), ""); });
  test("Windows addon cleanup does not load an unused GPU DLL and still cleans a loaded one", () => {
    const source = read("native/core.cpp"),
      cleanup = source.slice(source.indexOf("static void cleanup_sycl_runtime"), source.indexOf("static napi_value init_module")),
      output = at("addon-cleanup");
    assert(cleanup.startsWith("static void cleanup_sycl_runtime"));
    const fixture = `#include <cwchar>
      bool loaded = false; int calls = 0;
      void* GetModuleHandleW(const wchar_t* name) {
        return loaded && std::wcscmp(name, L"sycl.dll") == 0 ? reinterpret_cast<void*>(1) : nullptr;
      }
      void sycl_cleanup() noexcept { ++calls; }
      ${cleanup}
      int main() {
        cleanup_sycl_runtime(nullptr); if (calls != 0) return 1;
        loaded = true; cleanup_sycl_runtime(nullptr); return calls == 1 ? 0 : 2;
      }`;
    buildCpp(output, [ "-D_WIN32", "-x", "c++", "-" ], { ...compile, input: fixture });
    expectRun(output, [], { timeout: 10000 });
  });
  test("HIP rejects unusable scratch before initializing its factory or cleanup", () => {
    assertRows([ at("missing"), at("both"), "", "a".repeat(4097) ], (temporary) =>
      assert.equal(run("acpp-hip", "scratch-error", "both", { TMPDIR: temporary }), ""));
    assert.equal(run("acpp-hip", "scratch-error", "both", { TMPDIR: undefined, TMP: at("missing") }), "");
  });
  test("a scratch failure is retryable and a successful probe leaves no files behind", () => {
    const before = fs.readdirSync(at()).sort();
    assert.match(run("acpp-hip", "scratch-retry", "both", { TMPDIR: at("missing"), MOM_TEST_WRITABLE_TMP: at() }), /immutable route/);
    assert.deepEqual(fs.readdirSync(at()).sort(), before);
  });
  test("an unusable HIP scratch directory cannot affect other graphs or unused cleanup", () => {
    const extra = { TMPDIR: at("missing") };
    assert.match(run("oneapi", "work", "both", extra), /immutable route/);
    assert.equal(run("acpp-hip", "unused", "both", extra), "");
  });
  for (const key of [ "unknown", "/sdk/mom.node" ]) {
    test(`unlinked ${key} fails explicitly without fallback or library lookup`, () => { assert.equal(run(key, "reject"), ""); });
  }
  testValue("a null linked factory cannot turn into a silent alternate compiler",
    assert.equal, () => run("dpcpp", "reject", "both", { MOM_TEST_NULL_FACTORY: "1" }), "");
  testCases([
    [ "a compiler absent from this build is rejected even if another graph is available", "dpcpp" ],
    [ "Intel cannot silently use a graph built without its fast paths", "oneapi" ],
    [ "portable OpenCL cannot silently use a vendor-specific image", "dpcpp-opencl" ],
    [ "HIP-only images cannot silently stand in for a CUDA compiler key", "acpp-cuda" ],
  ], (_t, key) => assert.equal(run(key, "reject", "acpp"), ""));
  test("failed first initialization leaves selection retryable and cleanup harmless", () => { assert.match(run("unknown", "retry"), /owned cleanup/); });
  test("eager images with identical kernel IDs fail before main, deferred profiles do not", () => {
    dispatch("both", "work", { MOM_SYCL_COMPILER: "oneapi", MOM_TEST_EAGER_IMAGES: "1" }, 86);
    assert.match(run("oneapi"), /immutable route/);
  });
  testValue("Windows retires deferred images before the lazy SYCL runtime shutdown",
    assert.match, () => run("oneapi", "work", "windows"), /immutable route/);
  testCases([
    [ "Windows early cleanup preparation does not discover an unused GPU", "bad", "unused", "windows" ],
    [ "Windows late shutdown never removes a partially registered image", "oneapi", "registration-fault", "windows",
      { MOM_TEST_REGISTRATION_FAIL: "1" }],
    [ "a missing image descriptor fails locally without selecting another compiler", "dpcpp", "missing-images", "both",
      { MOM_TEST_OMIT_IMAGES: "1" }],
    [ "a partial registration failure cannot retry the same runtime bookkeeping", "oneapi", "registration-fault", "both",
      { MOM_TEST_REGISTRATION_FAIL: "1" }],
  ], (_t, ...args) => assert.equal(run(...args), ""));
  test("a descriptor shared across compiler profiles fails before dispatch", () => {
    dispatch("both", "unused", { MOM_TEST_ALIAS_IMAGES: "1" }, 88);
  });
  test("DPC++ registers its PearlHash V4 unit with its main bundle and needs both", () => {
    assert.equal(run("dpcpp", "missing-images", "both", { MOM_TEST_OMIT_V4_IMAGE: "1" }), "");
    // A fault on the V4 unit keeps the committed main bundle registered until exit, and never retires the faulty unit.
    assertRows([ "both", "windows" ], (lane) =>
      assert.equal(run("dpcpp", "registration-fault", lane, { MOM_TEST_REGISTRATION_FAIL: "2" }), ""));
    assert.match(run("dpcpp", "work", "windows"), /immutable route/);
  });
  test("a profile emitting more registration units than its contract fails before dispatch", () => {
    dispatch("both", "unused", { MOM_TEST_SURPLUS_IMAGES: "1" }, 91);
  });
  test("all maintained entrypoints are generated as direct typed forwards", () => {
    const header = read("sycl/lib.h"), source = gpuForwards(header);
    const entries = gpuTable(header, "mom_native_gpu_dpcpp").entries;
    assertRows(entries.filter((entry) => entry.name !== "sycl_cleanup"), ({ name }) =>
      assert.ok(source.includes(`selectedGpu().${name}(`)));
    assert.match(source, /void sycl_cleanup\(\) noexcept \{\n {2}mom::runtime::cleanupGpu\(\)/);
    assert.doesNotMatch(source, /switch|dlopen|LoadLibrary|getenv|fopen|nullptr/);
  });
  test("CUDA and HIP retain the original distinct C30 geometry, without requiring a GPU SDK", () => {
    for (const [ profile, bucket, chains ] of [[ "cuda", 13, 16 ], [ "hip", 12, 4 ]]) {
      const definitions = gpuProfile(String(profile)).definitions;
      const result = expectRun(cxx, [ "-x", "c++", "-E", "-P", "-DMOM_SYCL_ADAPTIVECPP", ...definitions,
        "-I", repo_3, "-" ], { input: '#include "sycl/c30/device.inc"\n', timeout: 10000 });
      assert.match(result.stdout, new RegExp(`C30_BUCKET_BITS = ${bucket}`));
      assert.match(result.stdout, new RegExp(`C30_SEED_BLOCKS_PER_ITEM = ${chains}u`));
    }
  });
});

describe("AdaptiveCpp atomic cache writes", () => {
  test("a failed optional write returns without throwing and cleans its temporary file", { timeout: process.platform === "win32" ? 90000 : 30000 }, t => {
    if (!acppHarness(t)) { return; }
    const patch = read("runtime/adaptivecpp-static.patch");
    const tail = side => patchSource(patch, "src/common/filesystem.cpp", { side, marker: "bool atomic_write(" });
    const beforeTail = tail("-"), afterTail = tail("+");
    assert.match(beforeTail, /fs::rename\(tmp_path, p\);/);
    assertMatches(afterTail, [ /fs::rename\(tmp_path, p, rename_error\)/, /fs::remove\(tmp_path, cleanup_error\)/ ]);

    // The unified diff carries only the changed tail; keep the same small,
    // unchanged file/opening scaffold around both versions of that tail.
    const functionScaffold = `
bool atomic_write(const std::string &filename, const std::string &data) {
  fs::path p{filename};
  std::string temp_file = std::to_string(random_number<std::size_t>())+".tmp";
  fs::path tmp_path = p.parent_path() / temp_file;
  std::ofstream ostr{tmp_path, std::ios::binary|std::ios::out|std::ios::trunc};
  if (!ostr.is_open()) return false;
`;
    const patchedKernelCache = patchSource(patch, "src/runtime/kernel_cache.cpp");
    const failureDiagnostic = patchedKernelCache.indexOf("Could not store JIT result in persistent kernel cache");
    const failedWriteReturn = patchedKernelCache.indexOf("return;", failureDiagnostic);
    const appdbStore = patchedKernelCache.indexOf("common::filesystem::persistent_storage::get()", failedWriteReturn);
    assert.ok(failureDiagnostic >= 0 && failedWriteReturn > failureDiagnostic && appdbStore > failedWriteReturn,
      "a failed optional cache write must return before the following appdb store operation");

    const writer = (name, body) => functionScaffold.replace("bool atomic_write(", `bool ${name}(`) + body;
    const harness = `
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <system_error>
namespace fs = std::filesystem;
template<class T> T random_number() {
  thread_local std::random_device rd;
  thread_local std::mt19937 gen{rd()};
  thread_local std::uniform_int_distribution<T> distribution{0};
  return distribution(gen);
}
${writer("atomic_write_before", beforeTail)}
${writer("atomic_write_after", afterTail)}
bool equals(const fs::path &file, const std::string &expected) {
  std::ifstream input(file, std::ios::binary);
  return input && std::string(std::istreambuf_iterator<char>(input), {}) == expected;
}
std::size_t entries(const fs::path &directory) {
  return static_cast<std::size_t>(std::distance(fs::directory_iterator(directory), fs::directory_iterator{}));
}
int main(int argc, char **argv) {
  const fs::path root{argv[1]};
  const fs::path ordinary = root / "ordinary";
  fs::create_directories(ordinary);
  const fs::path fresh = ordinary / "fresh.jit";
  if (!atomic_write_after(fresh.string(), "first") || !equals(fresh, "first")) return 10;
  const fs::path existing = ordinary / "existing.jit";
  { std::ofstream seed(existing); seed << "old"; }
  if (!atomic_write_after(existing.string(), "replacement") || !equals(existing, "replacement")) return 11;
  if (atomic_write_after((root / "missing" / "cache.jit").string(), "data")) return 12;

  const std::string overlong(256, 'x');
  const fs::path oldDir = root / "before";
  const fs::path newDir = root / "after";
  fs::create_directories(oldDir);
  fs::create_directories(newDir);
  const fs::path oldTarget = oldDir / overlong;
  const fs::path newTarget = newDir / overlong;
  bool oldThrew = false, oldReturned = false;
  try { atomic_write_before(oldTarget.string(), "compiled-kernel"); oldReturned = true; }
  catch (const fs::filesystem_error &) { oldThrew = true; }
  bool newThrew = false, newReturned = false, newResult = false;
  try { newResult = atomic_write_after(newTarget.string(), "compiled-kernel"); newReturned = true; }
  catch (const fs::filesystem_error &) { newThrew = true; }
  const auto oldLeftovers = entries(oldDir), newLeftovers = entries(newDir);
  std::cout << "before: threw=" << oldThrew << " returned=" << oldReturned << " leftovers=" << oldLeftovers << "\\n"
            << "after: threw=" << newThrew << " returned=" << newReturned << " result=" << newResult << " leftovers=" << newLeftovers << "\\n"
            << "ordinary: fresh=1 replace=1 missing=0\\n";
  if (!oldThrew || oldReturned || oldLeftovers != 1 || newThrew || !newReturned || newResult || newLeftovers != 0) return 13;
  return 0;
}
`;

    const root = tempDir(t, "mom-acpp-cache-");
    const result = runAcpp(root, "cache-write", harness, [], 20000, [ root ], { timeout: 5000 });
    assert.match(result.stdout, /before: threw=1 returned=0 leftovers=1/);
    assertMatches(result.stdout, [ /after: threw=0 returned=1 result=0 leftovers=0/, /ordinary: fresh=1 replace=1 missing=0/ ]);
  });
});

describe("Windows HIP device allocation placement", () => {
  test("actual allocator retries unpublished allocations and preserves errors and ownership", { timeout: process.platform === "win32" ? 240000 : 30000 }, t => {
    if (!acppHarness(t)) { return; }
    const patch = read("runtime/adaptivecpp-static.patch");
    // Exercise both sides of the production patch with the same allocator state.
    const body = side => patchSource(patch, "src/runtime/hip/hip_allocator.cpp", { side })
      .split("void *hip_allocator::raw_allocate_optimized_host")[0];
    const root = tempDir(t, "mom-hip-allocation-");
    const scaffold = `
#include <cassert>
#include <cstddef>
#include <iostream>
#include <string>
using std::size_t;
enum hipError_t { hipSuccess, oom, query_error, free_error, sync_error, old_error };
constexpr size_t gib = size_t{1} << 30;
struct Snapshot { size_t free = 6*gib, total = 16*gib; hipError_t error = hipSuccess; };
struct State {
  Snapshot snapshots[8];
  hipError_t allocations[3]{}, releases[2]{}, synchronizations[2]{};
  hipError_t last = hipSuccess, reported = hipSuccess;
  int mallocs = 0, infos = 0, frees = 0, syncs = 0;
  int tokens[3]{}; bool owned[3]{};
} h;
hipError_t record(hipError_t e) { if(e != hipSuccess) h.last = e; return e; }
hipError_t hipPeekAtLastError() { return h.last; }
hipError_t hipMalloc(void** p, size_t) {
  int i = h.mallocs++; assert(i < 3);
  *p = h.allocations[i] == hipSuccess ? &h.tokens[i] : nullptr;
  h.owned[i] = *p != nullptr; return record(h.allocations[i]);
}
hipError_t hipMemGetInfo(size_t* f, size_t* total) {
  assert(h.infos < 8); auto s = h.snapshots[h.infos++];
  *f = s.free; *total = s.total; return record(s.error);
}
hipError_t hipFree(void* p) {
  assert(h.frees < 2); auto e = h.releases[h.frees++];
  if(e == hipSuccess) for(int i=0;i<3;++i) if(p == &h.tokens[i]) h.owned[i] = false;
  return record(e);
}
hipError_t hipDeviceSynchronize() { assert(h.syncs < 2); return record(h.synchronizations[h.syncs++]); }
struct allocation_hints {};
struct hip_device_manager {
  static hip_device_manager& get() { static hip_device_manager m; return m; }
  void activate_device(int) {}
};
enum class error_type { memory_allocation_error };
struct error_code { const char* component; hipError_t value; };
struct error_info { const char* operation; error_code code; error_type type; };
void register_error(int, error_info info) { assert(h.reported == hipSuccess); h.reported = info.code.value; }
#define __acpp_here() 0
struct hip_allocator {
  int _dev = 0;
  void* raw_allocate(size_t, size_t, const allocation_hints&);
};
`;
    const cases = `
int main() {
  hip_allocator allocator;
  auto run = [&](size_t size = gib) { return allocator.raw_allocate(0, size, {}); };
  void* p;
  h = State{}; p = run(gib-1);
  assert(p && h.mallocs == 1 && h.infos == 0);
#if defined(BASELINE)
  h = State{}; h.snapshots[3].free -= gib; p = run();
  if(h.mallocs != 2 || h.frees != 1) { std::cout << "baseline leaves shared allocation unchanged\\n"; return 17; }
#elif !defined(_WIN32)
  h = State{}; p = run(); assert(p && h.mallocs == 1 && h.infos == 0);
#else
  h = State{}; h.last = old_error; p = run();
  assert(p && h.infos == 0 && h.last == old_error);
  h = State{}; h.snapshots[1].free -= gib; p = run();
  assert(p && h.mallocs == 1 && h.frees == 0);
  h = State{}; h.snapshots[3].free -= gib; p = run();
  assert(p == &h.tokens[1] && h.mallocs == 2 && h.frees == 1 && h.syncs == 1);
  assert(!h.owned[0] && h.owned[1] && h.reported == hipSuccess);
  h = State{}; p = run();
  assert(p == &h.tokens[2] && h.mallocs == 3 && h.frees == 2 && h.syncs == 2);
  assert(!h.owned[0] && !h.owned[1] && h.owned[2]);
  for(int query : {0, 1, 2, 3}) {
    h = State{}; h.snapshots[query].error = query_error; p = run();
    assert(h.reported == query_error && h.last == query_error);
    assert((p != nullptr) == (query == 1 || query == 3));
    if(p) assert(h.owned[query == 1 ? 0 : 1]);
  }
  h = State{}; h.releases[0] = free_error; p = run();
  assert(p == &h.tokens[0] && h.owned[0] && h.mallocs == 1);
  assert(h.reported == free_error && h.last == free_error);
  h = State{}; h.synchronizations[0] = sync_error; p = run();
  assert(!p && !h.owned[0] && h.mallocs == 1 && h.reported == sync_error);
  for(int allocation : {0, 1, 2}) {
    h = State{}; h.allocations[allocation] = oom; p = run();
    assert(!p && h.reported == oom && h.last == oom);
    for(bool owned : h.owned) assert(!owned);
  }
  h = State{}; h.snapshots[1].total -= gib; p = run();
  assert(p && h.mallocs == 1 && h.frees == 0);
  h = State{}; for(auto& s : h.snapshots) s.free = gib; p = run();
  assert(p && h.mallocs == 1 && h.frees == 0);
#endif
  std::cout << "allocation ownership, bounded retry and sticky errors passed\\n";
}
`;
    const variants = [
      [ "before", "-", [ "-D_WIN32", "-DBASELINE" ], 17 ],
      [ "windows", "+", [ "-D_WIN32" ], 0 ], [ "linux", "+", [], 0 ],
    ];
    for (const [ name, side, flags, expected ] of variants) {
      runAcpp(root, name, scaffold + body(side) + cases, flags, 15000, [], {
        timeout: 3000, status: expected, stdout: expected ? /baseline leaves shared allocation unchanged/ : /sticky errors passed/,
      });
    }
  });
});

const repo_1 = path.resolve(__dirname, ".."), patches = [ "runtime/adaptivecpp-static.patch", "runtime/adaptivecpp-jit.patch" ];

/** Only small local files/Git fixtures; no SDK, network, compiler, GPU or remote host. */
function fixture(t) {
  const root = plainTempDir(t, "mom-acpp-sources-"), source = path.join(root, "source"), output = path.join(root, "output");
  fs.mkdirSync(source);
  return { root, source, output, roots: { acpp: source }};
}

/** A deliberately incomplete checkout must never become valid just by matching a JSON hash. */
function fakeReceipt(f) {
  fs.writeFileSync(path.join(f.source, "header.h"), "fixture header\n");
  const files = sdkSourceFiles(f.source), receipt = { version: 2, target: "acpp", status: "PASS", compiled: false, buildOnly: true, publicationQualified: false,
    recipe: sourceInputs(repo_1, [], [ "scripts/prepare-native-sdk-sources.js", "scripts/native-sycl-inputs.js", "scripts/build-source-inputs.js", "scripts/build-environment.js", "scripts/native-hcf.js", ...patches ]),
    prepared: { acpp: { root: f.source, revision: syclRevision, paths: [], leaves: [], files,
      patches: Object.fromEntries(patches.map(file => [ path.join(repo_1, file), fileHash(path.join(repo_1, file)) ])) }}};
  const file = path.join(f.root, "sources.json"); fs.writeFileSync(file, JSON.stringify(receipt)); return file;
}

const sourceTest = fixtureTests({}, fixture);

describe("Pinned AdaptiveCpp offline source preparation", () => {
  sourceTest("requires explicit build-only admission before inspecting roots or creating output", f => {
    assert.throws(() => prepareSdkSources("acpp", f.roots, f.output, {}), /MOM_AOT_BUILD_ONLY/);
    assert.equal(fs.existsSync(f.output), false);
  });
  sourceTest("accepts exactly one source root, not a runtime or compiler cohort", f => {
    assert.deepEqual(validateSourceRoots(f.roots, f.output, { acpp: true }), f.roots);
    assertRows([{}, { acpp: f.source, extra: f.source }, { dpcpp: f.source }, { acpp: null }], (roots) =>
      assert.throws(() => validateSourceRoots(roots, f.output, { acpp: true })));
  });
  sourceTest("does not overwrite an existing output or source checkout", f => {
    fs.mkdirSync(f.output); fs.writeFileSync(path.join(f.output, "keep"), "preserve");
    // The producer executes on Linux; root-overlap admission below is portable.
    if (process.platform === "linux") {
      assert.throws(() => prepareSdkSources("acpp", f.roots, f.output, { MOM_AOT_BUILD_ONLY: "1" }), /new absolute output/);
    }
    assert.equal(fs.readFileSync(path.join(f.output, "keep"), "utf8"), "preserve");
    assert.throws(() => validateSourceRoots(f.roots, path.join(f.source, "child"), { acpp: true }), /overlaps/);
  });
  test("source aliases cannot hide output/source overlap", { skip: process.platform === "win32" }, t => {
    const f = fixture(t), alias = path.join(f.root, "alias"); fs.symlinkSync(f.source, alias, "dir");
    assert.throws(() => validateSourceRoots({ acpp: alias }, f.output, { acpp: true }), /real directory/);
    assert.throws(() => validateSourceRoots(f.roots, path.join(alias, "child"), { acpp: true }), /overlaps/);
  });
  test("missing original pinned objects fail before producing a checkout", { skip: process.platform !== "linux" },
    t => {
      const f = fixture(t), init = spawnSync("git", [ "init", "--quiet", "--template=", f.source ], { encoding: "utf8", env: sdkSourceEnvironment(process.env) });
      assert.equal(init.status, 0, init.stderr);
      assert.throws(() => prepareSdkSources("acpp", f.roots, f.output, { ...process.env, MOM_AOT_BUILD_ONLY: "1" }), /source input query failed: acpp/);
      assert.equal(fs.existsSync(f.output), false);
    });
  sourceTest("only the Git-aware inventory excludes its own root metadata", f => {
    fs.mkdirSync(path.join(f.source, ".git")); fs.writeFileSync(path.join(f.source, ".git/HEAD"), "metadata\n");
    fs.writeFileSync(path.join(f.source, "header.h"), "tracked\n");
    assert.deepEqual(Object.keys(sdkSourceFiles(f.source, true)), [ "header.h" ]);
    assert.deepEqual(Object.keys(sdkSourceFiles(f.source)), [ ".git/HEAD", "header.h" ], "archive cohorts keep complete membership checks");
  });
  test("Git-aware inventory still rejects unexpected source symlinks", { skip: process.platform === "win32" }, t => {
    const f = fixture(t); fs.symlinkSync(f.root, path.join(f.source, "escape"), "dir");
    assert.throws(() => sdkSourceFiles(f.source, true), /bounded regular files/);
  });
  testValue("AdaptiveCpp stages its complete reviewed patches in the index",
    assert.deepEqual, () => sdkPatchScope("acpp"), [ "--index" ]);
  sourceTest("new patch files remain visible to exact Git-diff admission", f => {
    const env = sdkSourceEnvironment(process.env);
    const git = (args) => {
      const result = spawnSync("git", [ "-C", f.source, ...args ], { env, encoding: "utf8" });
      assert.equal(result.status, 0, result.stderr); return result.stdout;
    };
    git([ "init", "--quiet", "--template=" ]);
    fs.writeFileSync(path.join(f.source, "original.h"), "original\n");
    fs.writeFileSync(path.join(f.source, "unchanged.h"), "unchanged\n"); git([ "add", "--", "original.h", "unchanged.h" ]);
    git([ "-c", "user.name=Source fixture", "-c", "user.email=fixture@invalid", "commit", "--quiet", "-m", "Original source" ]);
    const patch = path.join(f.root, "reviewed.patch"), scope = sdkPatchScope("acpp");
    fs.writeFileSync(patch, "diff --git a/original.h b/original.h\n--- a/original.h\n+++ b/original.h\n@@ -1 +1 @@\n-original\n+reviewed edit\ndiff --git a/added.h b/added.h\nnew file mode 100644\n--- /dev/null\n+++ b/added.h\n@@ -0,0 +1 @@\n+reviewed header\n");
    git([ "apply", ...scope, "--check", "--", patch ]); git([ "apply", ...scope, "--", patch ]);
    assert.match(git([ "diff", "HEAD", "--" ]), /new file mode 100644[\s\S]*reviewed header/);
    assert.equal(git([ "ls-files", "--others", "--exclude-standard" ]), "", "patch additions must not become invisible untracked files");
    assert.equal(git([ "ls-files" ]).trim(), "added.h\noriginal.h\nunchanged.h", "patch application must preserve unchanged tracked inputs");
  });
  sourceTest("wrong-target and incomplete JSON cannot certify a prepared checkout", f => {
    const file = path.join(f.root, "invalid.json");
    for (const target of [ "linux", "windows", "compiler", "acpp" ]) {
      fs.writeFileSync(file, JSON.stringify({ version: 2, target, status: "PASS" }));
      assert.throws(() => verifyPreparedSdkSources(file, "acpp"), /wrong-target/);
    }
  });
  test("a Git metadata symlink cannot turn a recorded inventory into a source proof", { skip: process.platform === "win32" }, t => {
    const f = fixture(t), file = fakeReceipt(f), foreign = path.join(f.root, "foreign"); fs.mkdirSync(foreign);
    fs.symlinkSync(foreign, path.join(f.source, ".git"), "dir");
    assert.throws(() => verifyPreparedSdkSources(file, "acpp"), /independent regular Git directory/);
    assert.deepEqual(fs.readdirSync(foreign), []);
  });
  sourceTest("borrowed Git objects are rejected without following or rewriting them", f => {
    const file = fakeReceipt(f); fs.mkdirSync(path.join(f.source, ".git/objects/info"), { recursive: true });
    const alternates = path.join(f.source, ".git/objects/info/alternates"); fs.writeFileSync(alternates, "/unrelated/objects\n");
    assert.throws(() => verifyPreparedSdkSources(file, "acpp"), /independent regular Git directory/);
    assert.equal(fs.readFileSync(alternates, "utf8"), "/unrelated/objects\n");
  });
  test("Git and extraction environment sanitization does not mutate the caller", () => {
    const input = { PATH: "/usr/bin", GIT_DIR: "/wrong", GIT_CONFIG_COUNT: "9", GIT_ALLOW_PROTOCOL: "https", TAR_OPTIONS: "--to-command=wrong" }, original = { ...input };
    const safe = sdkSourceEnvironment(input); assert.equal(safe["GIT_DIR"], undefined); assert.equal(safe["GIT_CONFIG_COUNT"], undefined);
    assert.equal(safe["GIT_ALLOW_PROTOCOL"], undefined); assert.equal(safe["TAR_OPTIONS"], undefined); assert.equal(safe.GIT_NO_LAZY_FETCH, "1"); assert.deepEqual(input, original);
  });
});

test.describe("Native in-process ELF linker SDK admission", () => {
  function sdk(t) {
    const root = tempDir(t, "mom-lld-inputs-");
    writeFiles(root, {
      "include/lld/Common/Driver.h": "fixture\n",
      "lib/cmake/lld/LLDConfigVersion.cmake": 'set(PACKAGE_VERSION "21.1.8")\n',
    });
    for (const name of [ "ELF", "Common" ]) { writeArchive(path.join(root, "lib", `liblld${name}.a`)); }
    return root;
  }

  test("admits matching self-contained archives without loading full archives into memory", t => {
    assert.deepEqual(lldInputs(undefined, "21.1.8"), []);
    const root = sdk(t);
    assert.deepEqual(lldInputs(root, "21.1.8"), [ "ELF", "Common" ].map(name => path.join(root, "lib", `liblld${name}.a`)));
    t.mock.method(fs, "readFileSync", file => {
      assert.equal(file, path.join(root, "lib/cmake/lld/LLDConfigVersion.cmake"));
      return 'set(PACKAGE_VERSION "21.1.8")\n';
    });
    assert.equal(lldInputs(root, "21.1.8").length, 2);
  });

  test("rejects relative roots, missing files, mixed LLVM versions and non-static archives", t => {
    assert.throws(() => lldInputs("relative", "21.1.8"), /absolute/);
    for (const file of [ "include/lld/Common/Driver.h", "lib/liblldELF.a", "lib/liblldCommon.a", "lib/cmake/lld/LLDConfigVersion.cmake" ]) {
      const root = sdk(t);
      fs.unlinkSync(path.join(root, file));
      assert.throws(() => lldInputs(root, "21.1.8"), /matching LLVM/);
    }
    assertThrowsEach(version => lldInputs(sdk(t), version), [ "20.1.8", "21.0.8", "21.1.7" ], /matching LLVM/);
    for (const signature of [ "!<thin>\n", "\x7fELF", "" ]) {
      const root = sdk(t);
      writeFile(path.join(root, "lib/liblldELF.a"), signature);
      assert.throws(() => lldInputs(root, "21.1.8"), /static ELF\/Common/);
    }
  });

  test("importing SDK validation cannot start a compiler or implicitly run a GPU", () => {
    expectRun(process.execPath, [ "-e", 'require("./scripts/native-jit-link")' ], {
      cwd: repo_3, stdout: "", stderr: "", timeout: 5000,
      env: { ...process.env, LLVM_CONFIG: "/unavailable", MOM_AOT_LLD_ROOT: "/unavailable" },
    });
  });
});

function checkLoad(executable, name, allowed, env) {
  expectRun(executable, [ name, allowed ? "allowed" : "denied" ], { stdout: "", timeout: 5000, env });
}

function portableCpuChecks(executable, cpuPath, denied) {
  const invoke = (name, allowed, optIn) =>
    checkLoad(executable, name, allowed, { ...process.env, MOM_REQUIRE_PORTABLE_CPU_TESTS: optIn });
  invoke(cpuPath, false);
  invoke(cpuPath, true, "1");
  for (const value of [ "", "0", "true", "01", "1 " ]) { invoke(cpuPath, false, value); }
  for (const name of denied) { invoke(name, false, "1"); }
  return invoke;
}

test.describe("Native application-library load boundary", { skip: process.platform === "win32" }, () => {
  const files = suiteBinary("mom-driver-library-", [
    "-DNDEBUG", native("driver-library.cpp"), path.join(__dirname, "../runtime/driver-library.cpp"),
  ]);
  const wrapFlags = [ "-Wl,--wrap=dlopen", "-Wl,--wrap=dlerror", "-Wl,--wrap=dlsym,--wrap=dlvsym", "-ldl" ];
  const check = (name, allowed, env) => checkLoad(files.executable, name, allowed, env);

  testRows("loader-spy failures stay observable under NDEBUG", [[ "libcuda.so.1", "denied" ], [ "libOpenCL.so.1", "allowed" ]],
    (args) => expectRun(files.executable, args, { status: 86, timeout: 5000 }));

  test("rejected libraries provide thread-local diagnostics and wildcard driver roots order newest first", () => {
    const errorBin = buildCpp(path.join(files.directory, "error-contract"), [
      native("driver-library-error.cpp"), path.join(__dirname, "../runtime/driver-library.cpp"),
      ...wrapFlags, "-pthread",
    ]);
    expectRun(errorBin, [], { timeout: 5000 });

    const rootBin = buildCpp(path.join(files.directory, "root-directories"), [
      native("driver-root-directories.cpp"), ...wrapFlags,
    ]);
    expectRun(rootBin, [ mkdir(path.join(files.directory, "roots")) ], { timeout: 5000 });
  });

  const allowed = [
    "<self>", "libcuda.so.1", "libcuda.so", "libcuda.so.2", "libcuda.so.1.1",
    "libnvidia-ptxjitcompiler.so.1", "libnvidia-ptxjitcompiler.so.2",
    "libnvidia-ml.so.1", "libnvidia-ml.so", "libnvidia-ml.so.2",
  ];
  const denied = [
    "", "libhsa-amd-aqlprofile64.so", "libhiprtc.so.7", "libamd_comgr.so.3", "libamdhip64.so.7", "libLLVM.so.21",
    "mom.node", "/tmp/libcuda.so.1", "../libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "libcuda.so.1.extra",
    "libCUDA.so.1", "libcuda.so.1x", "libcudaX.so.1", "libcuda.so.", "libcuda.so..1", "libcuda.so.1234567890",
    "libcuda.so.-1", "libcuda.so.1/x", "libcuda.so.1\n", "/tmp/libnvidia-ml.so.1", "libnvidia-ml.so.1a",
  ];
  for (const name of [ ...allowed, ...denied ]) {
    test(`${JSON.stringify(name)} is ${allowed.includes(name) ? "forwarded unchanged" : "rejected before loader access"}`, () => {
      check(name, allowed.includes(name));
    });
  }

  test("WSL's DXG thunk is refused on native Linux even when ROCr is asked for DXG", t => {
    if (fs.existsSync("/dev/dxg")) { t.skip("this host is a WSL guest"); return; }
    for (const name of [
      "librocdxg.so", "librocdxg.so.1", "librocdxg.so.2", "/opt/rocm-host/lib/librocdxg.so",
      "/opt/rocm-7.2.0/lib/librocdxg.so.1", "/usr/lib/x86_64-linux-gnu/librocdxg.so.1.2.2",
    ]) {
      for (const dxg of [ undefined, "1" ]) {
        check(name, false, { ...process.env, HSA_ENABLE_DXG_DETECTION: dxg });
      }
    }
  });

  test.describe("Level Zero system GPU driver identities", () => {
    const intel = [ "libze_intel_gpu.so.1", "libze_intel_gpu_legacy1.so.1", "libze_intel_gpu.so", "libze_intel_gpu.so.2",
      "libze_intel_gpu_legacy2.so.1" ];
    for (const name of [
      ...intel, "libze_loader.so.1", "libze_intel_npu.so.1", "libze_intel_vpu.so.1", "libze_intel_gpu.so.1.extra",
      "libZE_intel_gpu.so.1", "/tmp/libze_intel_gpu.so.1", "libze_intel_gpu_legacy.so.1", "libze_intel_gpu_legacyX.so.1",
      "../libze_intel_gpu.so.1", "/usr/lib/libze_intel_gpu.so.1", "libur_adapter_level_zero.so.0",
    ]) {
      test(`${name} is ${intel.includes(name) ? "forwarded unchanged" : "rejected"}`, () => check(name, intel.includes(name)));
    }
  });

  test.describe("OpenCL system GPU ICD identities", () => {
    for (const name of [
      "libigdrcl.so", "libigdrcl_legacy1.so", "libnvidia-opencl.so.1", "libamdocl64.so", "libamdocl64.so.2",
      "libRusticlOpenCL.so.1", "libamdocl64.so.3", "libigdrcl.so.2", "libigdrcl_legacy2.so", "libnvidia-opencl.so.2",
      "libRusticlOpenCL.so.2",
    ]) {
      testRows(`${name} supports SONAME and OS-library ICD registry paths`,
        [ "", "/usr/lib/x86_64-linux-gnu/intel-opencl/", "/usr/lib64/", "/lib/", "/lib64/" ],
        (prefix) => check(prefix + name, true));
    }
    for (const name of [
      "/tmp/libigdrcl.so", "../libigdrcl.so", "/opt/sdk/libigdrcl.so", "/usr/lib/../tmp/libigdrcl.so",
      "/usr/lib/./libigdrcl.so", "/usr/lib//libigdrcl.so", "/usr/lib/a\n/libigdrcl.so", "/usr/lib/a\\b/libigdrcl.so",
      "libigdrcl.so.extra", "libIGDRCL.so", "libOpenCL.so.1", "libintelocl.so", "libamdocl64.so.3x",
      "libigdrcl_legacyX.so", "/usr/lib/x86_64-linux-gnu/libamdocl64.so.3x", "libur_adapter_opencl.so.0", "/usr/lib/libLLVM.so.21",
    ]) {
      test(`${name} cannot turn the ICD exception into an application/plugin loader`, () => check(name, false));
    }

    test("the Intel CPU ICD path is accepted only for the exact explicit portable-CPU opt-in", () => {
      portableCpuChecks(files.executable, "/opt/intel/oneapi/redist/lib/libintelocl.so", [
        "libintelocl.so", "/opt/intel/oneapi/redist/lib/libintelocl.so.2026.22.10.0",
        "/opt/intel/oneapi/compiler/latest/lib/libintelocl.so", "/opt/intel/oneapi/redist/lib/../lib/libintelocl.so",
      ]);
    });
  });
});

test.describe("Windows OpenCL loader portable-CPU opt-in (mock Win32 loader)", { skip: process.platform === "win32" }, () => {
  directoryTest("only the standalone Intel CPU ICD install path is added by the exact opt-in", "mom-windows-opencl-policy-", (dir) => {
    const written = writeFiles(dir, {
      "windows.h": `#pragma once
typedef unsigned int DWORD, UINT;
typedef const char* LPCSTR;
typedef void *HANDLE, *HMODULE;
#define MAX_PATH 260
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#define LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR 0x00000100
DWORD GetEnvironmentVariableA(LPCSTR, char*, DWORD);
UINT GetSystemDirectoryA(char*, UINT);
HMODULE LoadLibraryExA(LPCSTR, HANDLE, DWORD);
`,
      "policy.cpp": `#define _WIN32
#include <stdlib.h>
#include <string.h>
#include "runtime/windows-opencl-driver.h"
static unsigned loads = 0; static char loaded[32768]; static DWORD loadFlags = 0;
DWORD GetEnvironmentVariableA(LPCSTR name, char* value, DWORD cap) {
  const char* s = getenv(name);
  if (!s) { return 0; }
  size_t n = strlen(s);
  if (n >= cap) { return (DWORD)(n + 1); }
  memcpy(value, s, n + 1);
  return (DWORD)n;
}
UINT GetSystemDirectoryA(char* value, UINT cap) {
  const char* s = "C:\\\\Windows\\\\System32";
  size_t n = strlen(s);
  if (n + 1 > cap) { return (UINT)(n + 1); }
  memcpy(value, s, n + 1);
  return (UINT)n;
}
HMODULE LoadLibraryExA(LPCSTR name, HANDLE, DWORD flags) {
  ++loads; strncpy(loaded, name, sizeof(loaded) - 1); loaded[sizeof(loaded) - 1] = 0; loadFlags = flags; return (HMODULE)1;
}
int main(int argc, char** argv) {
  if (argc != 3) return 86;
  const int expected = strcmp(argv[2], "allowed") == 0;
  HMODULE result = (HMODULE)mom_native_opencl_load_driver(argv[1]);
  if (loads != (unsigned)expected || result != (expected ? (HMODULE)1 : NULL)) return 86;
  if (expected && strcmp(loaded, argv[1]) != 0) return 86;
  const DWORD flags = strchr(argv[1], ':') ? LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR : LOAD_LIBRARY_SEARCH_SYSTEM32;
  return expected && loadFlags != flags ? 86 : 0;
}
`,
    });
    const executable = buildCpp(path.join(dir, "policy"), [ "-I", dir, "-I", repo_3, written["policy.cpp"] ]);
    const cpu = "C:\\Program Files (x86)\\Common Files\\Intel\\Shared Libraries\\bin\\intelocl64.dll";
    const invoke = portableCpuChecks(executable, cpu, [
      "C:\\Temp\\intelocl64.dll",
      "C:\\Program Files (x86)\\Common Files\\Intel\\Shared Libraries evil\\bin\\intelocl64.dll",
      "C:\\Program Files (x86)\\Common Files\\Intel\\Shared Libraries\\bin\\..\\intelocl64.dll",
    ]);
    for (const [ name, optIn ] of [
      [ "intelocl64.dll", undefined ], [ "intelocl64.dll", "1" ],
      [ "nvcuda.dll", undefined ], [ "C:\\Windows\\System32\\nvcuda.dll", undefined ],
    ]) { invoke(name, true, optIn); }
  });
});

test.describe("Native static ROCm SDK admission", () => {
  const names = [ "amdhip64", "hiprtc", "amd_comgr", "hsakmt-staticdrm", "elf", "drm_amdgpu", "drm", "numa" ];
  function sdk(t) {
    const root = tempDir(t, "mom-rocm-inputs-");
    writeFiles(root, {
      "include/hip/hip_runtime_api.h": "fixture\n",
      "include/hip/hiprtc.h": "fixture\n",
      "lib/cmake/hsa-runtime64/hsacore.so.link": "hsa_signal_load_acquire = hsa_signal_load_scacquire;\n",
    });
    for (const name of [ ...names, "hsa-runtime64" ]) { writeArchive(path.join(root, "lib", `lib${name}.a`)); }
    return root;
  }

  test("admits explicit self-contained archives and retains HSA once with its alias script", t => {
    assertThrowsEach(rocmInputs, [ undefined, "", "relative" ], /absolute/);
    const root = sdk(t), inputs = rocmInputs(root), hsa = path.join(root, "lib/libhsa-runtime64.a");
    assert.equal(inputs.include, path.join(root, "include"));
    assert.deepEqual(inputs.libraries, names.map(name => path.join(root, "lib", `lib${name}.a`)));
    assert.equal([ ...inputs.libraries, ...inputs.links ].filter(file => file === hsa).length, 1);
    assert.deepEqual(inputs.links, [
      "-Wl,--whole-archive", hsa, "-Wl,--no-whole-archive",
      "-Wl," + path.join(root, "lib/cmake/hsa-runtime64/hsacore.so.link"),
      "-Wl,--export-dynamic-symbol=amdgpu_device_get_fd",
    ]);
  });

  test("rejects missing files, non-archive signatures, unsafe HSA alias scripts and implicit device execution", t => {
    for (const file of [ "include/hip/hip_runtime_api.h", "include/hip/hiprtc.h", "lib/libhiprtc.a", "lib/libhsa-runtime64.a", "lib/libamd_comgr.a" ]) {
      const root = sdk(t);
      fs.unlinkSync(path.join(root, file));
      assert.throws(() => rocmInputs(root), /static ROCm/);
    }
    for (const signature of [ "!<thin>\n", "\x7fELF", "", "!<arch>" ]) {
      const root = sdk(t);
      writeFile(path.join(root, "lib/libhiprtc.a"), signature);
      assert.throws(() => rocmInputs(root), /static ROCm/);
    }
    for (const script of [ "", 'INPUT("/tmp/untrusted.so")\n', "hsa_a = hsa_b;\nINCLUDE extra.ld\n" ]) {
      const root = sdk(t);
      writeFile(path.join(root, "lib/cmake/hsa-runtime64/hsacore.so.link"), script);
      assert.throws(() => rocmInputs(root), /HSA alias/);
    }
    const result = runNode("scripts/native-sycl-inputs.js", [], {
      timeout: 5000, env: { ...process.env, MOM_AOT_SYCL_BACKEND: "hip", MOM_AOT_BUILD_ONLY: "0", PATH: "/unavailable" },
    });
    assertProperties(result, { status: 1, stdout: "" });
    assert.match(result.stderr, /verify fresh ownership/);
    assert.doesNotMatch(result.stderr, /ENOENT|spawn/);
  });

  test("the same HIPRTC adapter binds static symbols without breaking optional Engineering loading", {
    skip: process.platform === "win32" && "requires a host C++ compiler",
  }, t => {
    const root = sdk(t), header = read("sycl/hiprtc-api.h");
    const start = header.indexOf("class HiprtcApi {"), end = header.lastIndexOf("} // namespace mom");
    assert.ok(start > 0 && end > start);
    writeFile(path.join(root, "hiprtc-contract.inc"),
      `#include "${path.join(repo_3, "sycl/rtc-program.h")}"\nnamespace mom {\n${header.slice(start, end)}}\n`);
    for (const mode of [ "static", "engineering" ]) {
      const bin = buildCpp(path.join(root, mode), [
        ...(mode === "static" ? [ "-DMOM_STATIC_HIPRTC" ] : []), "-I", root, native("hiprtc-static.cpp"),
      ]);
      expectRun(bin, [], { stdout: "", timeout: 5000 });
    }
  });
});

test.describe("Native process-wide compiler gate", { skip: process.platform === "win32" }, () => {
  const files = suiteBinary("mom-compiler-gate-", [
    "-pthread", native("compiler-gate.cpp"), path.join(repo_3, "runtime/compiler-gate.cpp"),
  ]);
  for (const mode of [ "nest", "throw", "threads" ]) {
    for (const count of [ 1, 2, 8 ]) {
      test(`${mode} (${count}) preserves recursion, exclusion and release`, () => {
        expectRun(files.executable, [ mode, String(count) ], { timeout: 5000 });
      });
    }
  }

  test("all SYCL, COMGR and static GPU/compiler paths share and unwind the common gate", () => {
    const acppPatch = read("runtime/adaptivecpp-jit.patch");
    assertRows([ "partialTransformation", "fullTransformation", "prepareIR", "translatePreparedIR" ], (entry) =>
      assert.match(acppPatch, new RegExp(`bool LLVMToBackendTranslator::${entry}[^\\n]*\\{\\n` +
        String.raw`\+#ifdef ACPP_STATIC_RUNTIME\n\+  mom_native_compiler_lock\(\);\n\+  auto compilerGuard = llvm::make_scope_exit\(mom_native_compiler_unlock\);\n\+  resetStaticCompilerOptions\(\);`)));
    assert.match(acppPatch, /static void resetStaticCompilerOptions\(\) \{\n\+ {2}llvm::cl::ResetAllOptionOccurrences\(\);/);
    assert.match(acppPatch, /getRegisteredSubcommands\(\)[\s\S]*?entry.second->setDefault\(\)/);
    assert.equal((acppPatch.match(/^\+ {2}resetStaticCompilerOptions\(\);$/gm) || []).length, 4);

    const comgrPatch = read("runtime/rocm-comgr-resources.patch");
    assert.match(comgrPatch, /void COMGR::ensureLLVMInitialized\(\) \{\n\+#ifdef COMGR_EMBEDDED_RESOURCES\n\+ {2}mom_native_compiler_lock\(\);/);
    assert.match(comgrPatch, /amd_comgr_status_t ActionStatus;\n\+#ifdef COMGR_EMBEDDED_RESOURCES\n\+ {2}mom_native_compiler_lock\(\);[\s\S]*?Comgr actions in a mutally excusive/);
    assert.equal((comgrPatch.match(/make_scope_exit\(mom_native_compiler_unlock\)/g) || []).length, 2);
    assertRows([ "scripts/native-gpu-build.js", "scripts/native-sycl-inputs.js" ], (file) =>
      assert.match(fs.readFileSync(path.join(repo_3, file), "utf8"), /runtime\/compiler-gate\.cpp/));
  });
});

test.describe("Driver name families of the loader boundary", { skip: process.platform === "win32" }, () => {
  const files = suiteBinary("mom-driver-family-", [ native("driver-family.cpp") ], { timeout: 60000 });
  const run = (...args) => expectRun(files.executable, args, { timeout: 5000 }).stdout.trim().split("\n");

  test("each family admits its unversioned and digit-versioned names, matching helper/gpu-detect.js", () => {
    const cases = [
      [ "libcuda.so.1", "libcuda" ], [ "libcuda.so", "libcuda" ], [ "libcuda.so.2", "libcuda" ], [ "libcuda.so.1.1", "libcuda" ],
      [ "libnvidia-ml.so.1", "libnvidia-ml" ], [ "libnvidia-ptxjitcompiler.so.1", "libnvidia-ptxjitcompiler" ],
      [ "libze_intel_gpu.so.1", "libze_intel_gpu" ], [ "libze_intel_gpu_legacy1.so.1", "libze_intel_gpu_legacy" ],
      [ "libigdrcl.so", "libigdrcl" ], [ "libigdrcl_legacy1.so", "libigdrcl_legacy" ], [ "libamdocl64.so.3", "libamdocl64" ],
      [ "libnvidia-opencl.so.1", "libnvidia-opencl" ], [ "libRusticlOpenCL.so.1", "libRusticlOpenCL" ],
      [ "librocdxg.so", "librocdxg" ], [ "librocdxg.so.1.2.2", "librocdxg" ], [ "librocdxg.so.2", "librocdxg" ],
      [ "libcuda.so.1x", "-" ], [ "libcudaX.so.1", "-" ], [ "libcuda.so.", "-" ], [ "libcuda.so..1", "-" ],
      [ "libcuda.so.1234567890", "-" ], [ "libcuda.so.123456789", "libcuda" ], [ "libcuda.so.1.", "-" ],
      [ "libze_intel_gpu_legacy.so.1", "-" ], [ "libigdrcl_legacy1234567890.so", "-" ], [ "librocdxg.so.1.2.2-dev", "-" ],
      [ "librocdxg", "-" ], [ "libze_loader.so.1", "-" ], [ "libamdhip64.so.7", "-" ], [ "xlibcuda.so.1", "-" ],
    ];
    assert.deepEqual(run("match", ...cases.map(([ name ]) => name)), cases.map(([ , family ]) => family));
    const { driverFamily } = require("../helper/gpu-detect");
    for (const [ name, family ] of cases) { assert.equal(driverFamily(name)?.prefix ?? "-", family, name); }
  });

  test("versions order numerically, and a directory yields the requested name, else its newest family member", t => {
    assert.deepEqual(run("compare", "librocdxg.so.1.2.2", "librocdxg.so.1"), [ "1" ]);
    assert.deepEqual(run("compare", "librocdxg.so.10", "librocdxg.so.9"), [ "1" ]);
    assert.deepEqual(run("compare", "/opt/rocm-7.9.1/lib", "/opt/rocm-7.10.0/lib"), [ "-1" ]);
    assert.deepEqual(run("compare", "libcuda.so.1", "libcuda.so.1"), [ "0" ]);
    const root = tempDir(t, "mom-driver-dir-");
    writeFiles(root, [ "librocdxg.so.1", "librocdxg.so.1.2.2", "librocdxg.so.10x", "librocdxg.so.9", "libcuda.so.1.1" ], "");
    assert.deepEqual(run("pick", root, "librocdxg.so"), [ path.join(root, "librocdxg.so.9") ]);
    assert.deepEqual(run("pick", root, "librocdxg.so.1"), [ path.join(root, "librocdxg.so.1") ]);
    assert.deepEqual(run("pick", root, "libcuda.so.1"), [ path.join(root, "libcuda.so.1.1") ]);
    assert.deepEqual(run("pick", root, "libnvidia-ml.so.1"), [ "-" ]);
  });
});

test.describe("Native ROCm self-symbol preservation", { skip: process.platform !== "linux" }, () => {
  directoryTest("one narrow self export survives GC without admitting an application shared library", "mom-drm-self-", (dir) => {
    for (const exported of [ false, true ]) {
      const bin = buildCpp(path.join(dir, exported ? "after" : "before"), [
        "-ffunction-sections", native("drm-self-export.cpp"), "-Wl,--gc-sections",
        ...(exported ? [ "-Wl,--export-dynamic-symbol=amdgpu_device_get_fd" ] : []), "-ldl",
      ]);
      expectRun(bin, [ "probe" ], { status: exported ? 0 : 3, timeout: 5000 });
    }
  });
});

describe("Native JIT closure identity", () => {
  const a = "a".repeat(64), b = "b".repeat(64), recipes = { "runtime/main.cpp": a },
    first = { role: "sdk/0", sha256: a }, second = { role: "gpu/0", sha256: b }, artifacts = [ first, second ];

  test("same admitted closure is deterministic, emits 32 bytes, ignores recipe insertion order and scales past 128 files", () => {
    const tag = nativeJitCacheTag("linux-x64", artifacts, recipes);
    assert.equal(tag, nativeJitCacheTag("linux-x64", artifacts, recipes));
    assert.equal((nativeJitCacheHeader(tag).match(/0x[a-f0-9]{2}/g) || []).length, 32);
    assert.equal(nativeJitCacheTag("linux-x64", artifacts, { "runtime/main.cpp": a, "scripts/build.js": b }),
      nativeJitCacheTag("linux-x64", artifacts, { "scripts/build.js": b, "runtime/main.cpp": a }));
    const grown = Object.fromEntries(Array.from({ length: 200 }, (_, index) => [ `runtime/file-${index}.cpp`, a ]));
    assert.match(nativeJitCacheTag("linux-x64", artifacts, grown), /^[a-f0-9]{64}$/);
  });

  test("SDK contents, link order, target, runtime recipe, archive mode and relocated file bytes govern identity", t => {
    const base = nativeJitCacheTag("linux-x64", artifacts, recipes);
    for (const changed of [
      nativeJitCacheTag("windows-x64", artifacts, recipes),
      nativeJitCacheTag("linux-x64", [ ...artifacts ].reverse(), recipes),
      nativeJitCacheTag("linux-x64", [{ role: "sdk/0", sha256: b }, second ], recipes),
      nativeJitCacheTag("linux-x64", artifacts, { "runtime/main.cpp": b }),
    ]) { assert.notEqual(changed, base); }

    const linked = nativeJitCacheTag("linux-x64", [ first ], recipes, [ "@sdk/0" ]);
    assert.notEqual(linked, nativeJitCacheTag("linux-x64", [ first ], recipes, [ "--whole-archive", "@sdk/0", "--no-whole-archive" ]));
    assert.notEqual(linked, nativeJitCacheTag("linux-x64", [{ role: "whole/0", sha256: a }], recipes, [ "@sdk/0" ]));

    const root = tempDir(t, "mom-jit-tag-");
    const left = writeFile(path.join(root, "left.lib"), "same admitted bytes");
    const right = writeFile(path.join(root, "right.lib"), "same admitted bytes");
    const admitted = admittedJitCacheTag(repo_3, "windows-x64", { sdk: [ left ]});
    assert.equal(admitted, admittedJitCacheTag(repo_3, "windows-x64", { sdk: [ right ]}));
    writeFile(right, "changed linked SDK");
    assert.notEqual(admitted, admittedJitCacheTag(repo_3, "windows-x64", { sdk: [ right ]}));
  });

  testRejections("missing inputs, duplicate roles, absolute recipe paths, bad link directives and malformed tags fail closed",
    fn => fn(), () => [
      [ () => nativeJitCacheTag("linux-x64", [ first ], recipes, [ "bad\noption" ]), /link plan/ ],
      [ () => nativeJitCacheTag("linux-x64", [], recipes), /closure/ ],
      [ () => nativeJitCacheTag("linux-x64", [ first, first ], recipes), /artifact/ ],
      [ () => nativeJitCacheTag("linux-x64", artifacts, { "/tmp/main.cpp": a }), /recipe/ ],
      [ () => nativeJitCacheHeader("invalid"), /tag/ ],
    ]);
});

const gyp = fs.readFileSync(path.join(__dirname, "../binding.gyp"), "utf8");
const rangeFlag = "-fno-sycl-id-queries-fit-in-int";
const sdkRoot = process.env["MOM_TEST_DPCPP_SDK"];

/**
 * The compiler-backed check is deliberately opt-in. It never executes a generated image or
 * opens a SYCL runtime; the device-link driver's saved post-link property is the assertion.
 */
test.describe("Native Intel ID-query metadata", () => {
  test("maintained Intel device linking emits size_t ID-query metadata", { skip: process.platform !== "linux" ?
    "DPC++ compiler regression is Linux-only" : !sdkRoot ? "Set MOM_TEST_DPCPP_SDK to run the compiler-backed check" : false }, t => {
    assert.ok(sdkRoot && path.isAbsolute(sdkRoot), "MOM_TEST_DPCPP_SDK must be an absolute SDK path");
    assert.doesNotMatch(sdkRoot, /[\0\r\n]/, "MOM_TEST_DPCPP_SDK must be a literal path");
    assert.ok(fs.statSync(sdkRoot).isDirectory(), "MOM_TEST_DPCPP_SDK must name a directory");

    const auditEnv = process.env["MOM_TEST_DPCPP_AUDIT"];
    const output = auditEnv ?? plainTempDir(t, "mom-dpcpp-range-");
    if (auditEnv !== undefined) {
      assert.ok(path.isAbsolute(auditEnv), "MOM_TEST_DPCPP_AUDIT must be absolute");
      assert.doesNotMatch(auditEnv, /[\0\r\n]/, "MOM_TEST_DPCPP_AUDIT must be a literal path");
      fs.mkdirSync(auditEnv, { recursive: true });
      assert.deepEqual(fs.readdirSync(auditEnv), [], "refusing to overwrite an existing regression audit");
    }

    const compiler = path.join(sdkRoot, "bin/clang++");
    assertRows([ compiler, path.join(sdkRoot, "bin/clang-offload-bundler"), path.join(sdkRoot, "bin/llvm-spirv") ], (tool) =>
      assert.ok(fs.statSync(tool).isFile(), "missing selected DPC++ tool: " + tool));
    const source = path.join(output, "range.cpp");
    fs.writeFileSync(source, "#include <sycl/sycl.hpp>\n\nint main() {\n  sycl::queue queue;\n  queue.single_task([=] {});\n  queue.wait();\n  return 0;\n}\n", { flag: "wx" });
    writeJsonExclusive(path.join(output, "scope.json"), { version: 1,
      covers: [ "maintained Intel dpcppGpuFlags compilation", "maintained deviceLinkArgs driver path", "compiler-generated default versus alias post-link .prop metadata" ],
      doesNotCover: [ "GPU discovery or runtime launch", "B580 correctness, throughput, shape/rank qualification", "full application graph or release admission" ],
      source, sdk: sdkRoot, rangeFlag, productionQualified: false });

    function run(label, command, args) {
      fs.writeFileSync(path.join(output, label + ".command.json"), JSON.stringify({ command, args }) + "\n", { flag: "wx" });
      const result = spawnSync(command, args, { cwd: output, encoding: "utf8", timeout: 120000, maxBuffer: 16 << 20 });
      fs.writeFileSync(path.join(output, label + ".log"), (result.stdout || "") + (result.stderr || ""),
        { flag: "wx" });
      assert.equal(result.error, undefined, label + ": " + (result.error?.message || "spawn failed"));
      assert.equal(result.signal, null, label + ": terminated by " + result.signal);
      assert.equal(result.status, 0, label + ": " + (result.stderr || result.stdout));
    }

    const defaultGyp = gyp.replaceAll(rangeFlag, "");
    const defaultCompile = [ ...dpcppGpuFlags(defaultGyp, "oneapi"), "-fsycl-targets=spir64", "-fPIC" ];
    const aliasCompile = [ ...dpcppGpuFlags(gyp, "oneapi"), "-fsycl-targets=spir64", "-fPIC" ];
    const defaultObject = path.join(output, "default.o"), aliasObject = path.join(output, "alias.o");
    run("compile-default", compiler, [ ...defaultCompile, "-c", source, "-o", defaultObject ]);
    run("compile-alias", compiler, [ ...aliasCompile, "-c", source, "-o", aliasObject ]);

    const defaultDevice = path.join(output, "default-device.o"), aliasDevice = path.join(output, "alias-device.o");
    const defaultLink = deviceLinkArgs(defaultGyp, undefined, [ defaultObject ], defaultDevice, "oneapi");
    const aliasLink = deviceLinkArgs(gyp, undefined, [ aliasObject ], aliasDevice, "oneapi");
    assert.equal(defaultLink.filter(flag => flag === rangeFlag).length, 0, "default device link unexpectedly carries the alias");
    assert.equal(aliasLink.filter(flag => flag === rangeFlag).length, 1, "maintained device link dropped or duplicated the alias");
    run("device-link-default", compiler, [ "-save-temps", ...defaultLink ]);
    run("device-link-alias", compiler, [ "-save-temps", ...aliasLink ]);

    const properties = (prefix) => {
      const files = fs.readdirSync(output).filter(name => name.startsWith(prefix + "-spir64_") && name.endsWith(".prop"));
      assert.equal(files.length, 1, prefix + " compiler did not retain exactly one post-link property file");
      return path.join(output, files[0] || "");
    };
    const defaultProperty = properties("default"), aliasProperty = properties("alias");
    const defaultText = fs.readFileSync(defaultProperty, "utf8"), aliasText = fs.readFileSync(aliasProperty, "utf8");
    assert.doesNotMatch(defaultText, /^idQueriesRange=/m, "default device-link metadata unexpectedly selects size_t IDs");
    assert.equal((aliasText.match(/^idQueriesRange=1\|2$/gm) || []).length, 1, "alias device-link metadata is not mode2");
    assert.equal((aliasText.match(/^idQueriesRange=/gm) || []).length, 1, "alias device-link metadata is ambiguous");

    writeJsonExclusive(path.join(output, "result.json"), { version: 1, productionQualified: false,
      defaultProperty: { file: defaultProperty, sha256: fileHash(defaultProperty), text: defaultText },
      aliasProperty: { file: aliasProperty, sha256: fileHash(aliasProperty), text: aliasText },
      defaultObjectSha256: fileHash(defaultObject), aliasObjectSha256: fileHash(aliasObject),
      defaultDeviceSha256: fileHash(defaultDevice), aliasDeviceSha256: fileHash(aliasDevice),
      defaultLink, aliasLink });
  });
});

test.describe("NexaPoW intensity selector", { skip: process.platform !== "linux" }, () => {
  test("the production selector keeps CUDA memory tiers, overrides, and other backends", t => {
    const fixture = String.raw`
constexpr uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;
namespace mom::nvidia { inline int compute_capability(const sycl::device& device) noexcept { return device.sm; } }
inline bool mom_is_cuda(const sycl::device& device) { return device.cuda; }
inline bool sycl_is_level_zero_gpu(const sycl::device& device) { return device.level_zero; }
inline bool mom_is_linux_alchemist(const sycl::device& device) { return device.alchemist; }
${deviceHelper("inline bool mom_parse_env_u32(const char* name, uint32_t& out)")}
${deviceHelper("inline uint64_t mom_planned_memory(const sycl::device& dev, const char* const env)")}
${selector("static unsigned nexapow_intensity(const sycl::device& dev)")}
static int check(const char* label, uint64_t memory, bool cuda, bool level_zero, bool alchemist, unsigned expected, const char* override_value = nullptr, int sm = 0) {
  if (override_value) setenv("MOM_NEXAPOW_INTENSITY", override_value, 1);
  else unsetenv("MOM_NEXAPOW_INTENSITY");
  const unsigned actual = nexapow_intensity(sycl::device{80, memory, "", 0, cuda, level_zero, alchemist, sm});
  if (actual == expected) return 0;
  std::fprintf(stderr, "%s: expected %u, got %u\n", label, expected, actual);
  return 1;
}
// MOM_NEXAPOW_MEMORY_MIB plans for a smaller card and never for a larger one.
static int planned(const char* label, uint64_t memory, bool cuda, const char* mib, unsigned expected) {
  setenv("MOM_NEXAPOW_MEMORY_MIB", mib, 1);
  const int failed = check(label, memory, cuda, false, false, expected);
  unsetenv("MOM_NEXAPOW_MEMORY_MIB");
  return failed;
}
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
int main() {
  return check("CUDA 5 GiB", 5 * GiB, true, false, false, 1u << 20) ||
         check("CUDA 8 GiB", 8 * GiB, true, false, false, 1u << 20) ||
         check("CUDA immediately below 10 GiB", 10 * GiB - 1, true, false, false, 1u << 20) ||
         check("CUDA 10 GiB boundary", 10 * GiB, true, false, false, 1u << 22) ||
         check("CUDA 15 GiB boundary", 15 * GiB, true, false, false, 1u << 23) ||
         check("CUDA 448 MiB below 5 GiB on the staged route", 5 * GiB - 448 * MiB, true, false, false, 1u << 20) ||
         check("CUDA below the 5 GiB class", 5 * GiB - 448 * MiB - 1, true, false, false, 0) ||
         check("override takes precedence over CUDA tier", 5 * GiB, true, false, false, 12345, "12345") ||
         planned("CUDA 16 GiB planned as 8 GiB", 16 * GiB, true, "8192", 1u << 20) ||
         planned("CUDA 8 GiB planned as 16 GiB", 8 * GiB, true, "16384", 1u << 20);
}
#else
int main() {
  return check("non-CUDA 5 GiB", 5 * GiB, false, false, false, 1u << 20) ||
         check("non-CUDA 8 GiB", 8 * GiB, false, false, false, 1u << 20) ||
         check("Level Zero 8 GiB", 8 * GiB, false, true, false, 1u << 20) ||
         check("Alchemist 8 GiB", 8 * GiB, false, true, true, 1u << 20) ||
         check("non-CUDA 448 MiB below 5 GiB on the staged route", 5 * GiB - 448 * MiB, false, false, false, 1u << 20) ||
         check("non-CUDA below the 5 GiB class", 5 * GiB - 448 * MiB - 1, false, false, false, 0) ||
         planned("non-CUDA 16 GiB planned as 8 GiB", 16 * GiB, false, "8192", 1u << 20) ||
         check("CUDA 8 GiB on the DPC++ worker", 8 * GiB, true, false, false, 1u << 20) ||
         check("Ada 8 GiB on the DPC++ worker", 8 * GiB, true, false, false, 1u << 21, nullptr, 89) ||
         check("Ampere 8 GiB on the DPC++ worker", 8 * GiB, true, false, false, 1u << 20, nullptr, 86) ||
         check("Ada 16 GiB keeps the 15 GiB tier", 16 * GiB, true, false, false, 1u << 23, nullptr, 89) ||
         check("Ada 8 GiB override", 8 * GiB, true, false, false, 12345, "12345", 89) ||
         check("non-CUDA 10 GiB", 10 * GiB, false, false, false, 1u << 22) ||
         check("Level Zero 10 GiB", 10 * GiB, false, true, false, 1u << 21) ||
         check("Alchemist 10 GiB", 10 * GiB, false, true, true, 1u << 22) ||
         check("override takes precedence over generic tier", 5 * GiB, false, false, false, 12345, "12345") ||
         planned("non-CUDA 16 GiB planned as 10 GiB", 16 * GiB, false, "10240", 1u << 22) ||
         planned("non-CUDA 16 GiB planned as 0 MiB", 16 * GiB, false, "0", 1u << 23);
}
#endif
`;
    // The DPC++ worker's CUDA definition enables the SM 8.9 branch.
    for (const flag of [ "-DMOM_SYCL_ADAPTIVECPP_CUDA=1", "-DMOM_SYCL_HAS_CUDA=1" ]) {
      runSelector(t, fixture, [ flag ], "c++17");
    }
  });
});

test.describe("Native NVIDIA SDK-typed metadata and owned driver lifecycle", { skip: process.platform !== "linux" }, () => {
  const fixture = suiteFixture("mom-native-nvidia-", root => {
    for (const variant of [ "enabled", "stub" ]) {
      buildCpp(path.join(root, variant), [ "-DNDEBUG", "-static-libstdc++", "-static-libgcc", "-I", repo_3, "-I", native("nvml"),
        ...(variant === "enabled" ? [ "-DMOM_NATIVE_NVML_METADATA" ] : []), path.join(repo_3, "runtime/nvidia-metadata.cpp"),
        native("nvidia-metadata.cpp") ]);
    }
  });
  for (const mode of [ "mixed", "twice", "missing-driver", "missing-symbol", "init-error", "count-error", "zero", "huge-count", "handle-error",
    "null-handle", "second-error", "unset", "negative-major", "zero-major", "negative-minor", "bad-minor", "overflow", "shutdown-error", "throw", "stub" ]) {
    test(`${mode}: conservative results, exact driver identity and balanced owned initialization`, () => {
      expectRun(path.join(fixture.directory, mode === "stub" ? "stub" : "enabled"), [ mode ],
        { timeout: 5000, stdout: /cleanup passed; no real GPU driver/ });
    });
  }
});

test.describe("Native NVIDIA policy without an external utility", () => {
  function run(body) {
    const prelude = 'const cp=require("node:child_process");cp.spawnSync=()=>{throw new Error("forbidden utility")};' +
      `const assert=require("node:assert/strict");const policy=require(${JSON.stringify(path.join(repo_3, "compiler-policy.js"))});`;
    expectRun(process.execPath, [ "--max-old-space-size=128", "-e", prelude + body ], { encoding: "utf8", timeout: 10000,
      env: { ...process.env, PATH: "/unavailable", MOM_NVIDIA_COMPUTE_CAPABILITY: undefined }});
  }
  testCases([
    [ "mixed physical capabilities retain the conservative minimum despite visibility/index masks",
      "global.__momNativeCore={nvidiaComputeCapabilities:()=>[120,70]};assert.equal(policy.nvidiaComputeCapability({CUDA_VISIBLE_DEVICES:'0',MOM_GPU_INDEX:'1'}),70);" +
        "assert.equal(policy.nvidiaComputeCapability({CUDA_VISIBLE_DEVICES:'GPU-8932f937-d72c-4106-c12f-20bd9faed9f6'}),70);" ],
    [ "native capability queries are cached once per process",
      "let calls=0;global.__momNativeCore={nvidiaComputeCapabilities:()=>{calls++;return [120]}};assert.equal(policy.nvidiaComputeCapability({}),120);assert.equal(policy.nvidiaComputeCapability({}),120);assert.equal(calls,1);" ],
    [ "an older native bridge without metadata does not fall back to spawning a utility",
      "global.__momNativeCore={};assert.equal(policy.nvidiaComputeCapability({}),null);" ],
    [ "an empty native query remains unknown",
      "global.__momNativeCore={nvidiaComputeCapabilities:()=>[]};assert.equal(policy.nvidiaComputeCapability({}),null);" ],
    [ "non-array results cannot select an optimistic architecture",
      "global.__momNativeCore={nvidiaComputeCapabilities:()=>120};assert.equal(policy.nvidiaComputeCapability({}),null);" ],
    [ "a partial or malformed list cannot discard a problematic physical device",
      "global.__momNativeCore={nvidiaComputeCapabilities:()=>[120,null]};assert.equal(policy.nvidiaComputeCapability({}),null);" ],
    [ "explicit valid overrides do not query hardware",
      "global.__momNativeCore={nvidiaComputeCapabilities:()=>{throw Error('must not query')}};assert.equal(policy.nvidiaComputeCapability({MOM_NVIDIA_COMPUTE_CAPABILITY:'6.1'}),61);" ],
    [ "invalid overrides fail before native driver access",
      "global.__momNativeCore={nvidiaComputeCapabilities:()=>{throw Error('must not query')}};assert.throws(()=>policy.nvidiaComputeCapability({MOM_NVIDIA_COMPUTE_CAPABILITY:'bad'}),/Invalid MOM_NVIDIA/);" ],
    [ "unexpected native exceptions remain visible",
      "global.__momNativeCore={nvidiaComputeCapabilities:()=>{throw Error('native allocation')}};assert.throws(()=>policy.nvidiaComputeCapability({}),/native allocation/);" ],
    [ "Engineering Mode retains its existing utility query and parsing",
      "let calls=0;cp.spawnSync=()=>{calls++;return {status:0,stdout:'12.0\\n7.0\\n'}};delete require.cache[require.resolve(" + JSON.stringify(path.join(repo_3, "compiler-policy.js")) + ")];const original=require(" + JSON.stringify(path.join(repo_3, "compiler-policy.js")) + ");assert.equal(original.nvidiaComputeCapability({}),70);assert.equal(calls,1);" ],
  ], (_t, body) => run(body));
  test("the native Core bridge forwards only its host capability primitive", () => {
    const core = require("../runtime/core"), saved = globalThis.__momNvidiaComputeCapabilities, values = [ 120, 70 ];
    try { globalThis.__momNvidiaComputeCapabilities = () => values; assert.equal(core.nvidiaComputeCapabilities(), values); } finally {
      if (saved) { globalThis.__momNvidiaComputeCapabilities = saved; } else { Reflect.deleteProperty(globalThis, "__momNvidiaComputeCapabilities"); }
    }
  });
});

test.describe("Native NVIDIA metadata header admission", () => {
  const directory = t => plainTempDir(t, "mom-nvml-header-");
  test("CPU-only proof builds do not select an installed GPU SDK implicitly", () => { assert.equal(nvmlMetadataInput(undefined), null); });
  for (const value of [ "", "relative/nvml.h", 1, "/sdk/nvml.h\n", "/sdk/nvml.h\0" ]) {
    test(`${JSON.stringify(value)} is rejected before header access`, () => { assert.throws(() => nvmlMetadataInput(value), /absolute NVML/); });
  }
  fixtureTest("directories are not compiler-header inputs", directory, (root) => {
    assert.throws(() => nvmlMetadataInput(root), /bounded regular/);
  });
  test("a modified/unreviewed header fails the content pin", t => {
    const file = path.join(directory(t), "nvml.h"); fs.writeFileSync(file, "unreviewed\n");
    assert.throws(() => nvmlMetadataInput(file), /reviewed 12\.9\.79/);
  });
  test("oversized SDK inputs are rejected before reading a large buffer", t => {
    const file = path.join(directory(t), "large.h"), fd = fs.openSync(file, "w");
    try { fs.ftruncateSync(fd, (2 << 20) + 1); } finally { fs.closeSync(fd); }
    assert.throws(() => nvmlMetadataInput(file), /bounded regular/);
  });
});
