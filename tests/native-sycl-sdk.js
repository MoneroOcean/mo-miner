"use strict";

const { assertIncludes, compilerSelectionTests, usageTests, test, assert, fs, path, spawnSync, assertFields,
  assertThrowsEach, compilePrivateFixture, directoryTest, fixtureTests, hostSuite, tempDir, testCases,
  testRejections, testRows, testValue, writeArchive, writeFile, writeFiles, cppWarnings, expectRun, testThrows,
  rejectChanges } = require("./common/host-test");
const { cudaRuntimeInputs, admitSyclSource, validateStaticSyclBackendCache, countHcfKernelGlobals, hcfReproPlan,
  hcfReproFailures, staticSyclRecipeFiles, rocmInputs,
  staticSyclInputs } = require("../scripts/native-sycl-inputs");
const { parseHcfObject, inspectHcfObjects, assertUniqueHcfIds } = require("../scripts/native-hcf");
const { staticSyclSdkPlan, sdkStage, buildStaticSyclSdk, admitCudaLibraries, cmakeCompilerPath, compilerEnvironment,
  sdkHostEnvironment, verifyCompilerEnvironment, staticSyclValidationEnvironment,
  hostCompilerEvidence } = require("../scripts/build-native-sycl-sdk");
const { cudaBuildHeaders } = require("../scripts/native-gpu-build");
const { fileHash, sourceInputs } = require("../scripts/build-source-inputs");
const vm = require("node:vm");
const { pins, archiveNames, hsakmtInstallArchiveName, xxdPin, validateConfig, rocmHostPlan, hostEnvironment,
  withPrivateBuildDirectories, parsePackageOrigin, compileDepfiles, readCompileDatabase, useStableHipPchStdin,
  patchExportedHipPchScript, useExplicitRocrDeviceLibPath, patchExportedRocrDeviceLibPath,
  useCoalescedRocrAsyncEvents, patchExportedRocrAsyncEvents,
  buildRocmHostRuntime } = require("../scripts/build-native-rocm-host-runtime");
const { prepareRocmHostAdmission } = require("../scripts/native-ci-linux-rocm");
const { comgrSdkPlan, comgrDeviceInputs, comgrDependencies, buildComgrSdk, comgrSdkInputs, verifyComgrSdkSelection,
  revision, recipeFiles } = require("../scripts/build-native-comgr-sdk");
const { linuxSysrootRecord, linuxSysrootReceiptSha256 } = require("../scripts/native-linux-sysroot");
const { nativeComgrLinkInputs } = require("../scripts/build-native-application");

function fixture(t) {
  const root = tempDir(t, "mom-sycl-sdk-");
  const names = [ "cudart_static", "culibos" ];
  const libraries = names.map(name => writeArchive(path.join(root, "lib64/lib" + name + ".a")));
  const cache = names.map((name, i) => `CUDA_${name}_LIBRARY:FILEPATH=${libraries[i]}`).join("\n");
  const calls = [];
  const run = (command, args) => { calls.push([ command, ...args ]); return "#define CUDA_VERSION 12090\n#define CUDART_VERSION 12090\n"; };
  return { root, libraries, cache, calls, run };
}

function hcfBytes(id = "123", payload = Buffer.from([ 0x42, 0x43, 0xc0, 0xde, 1 ]), metadata = "") {
  const header = Buffer.from(`object-id=${id}\ngenerator=hipSYCL SSCP\nstart=0\nsize=${payload.length}\n${metadata}`);
  return Buffer.concat([ Buffer.from("\0"), header, Buffer.from("__acpp_hcf_binary_appendix"), payload, Buffer.from("\0") ]);
}

function reproRecords(payloadChanges) {
  const original = { id: "1", deviceIRSha256: "ir1", objectSha256: "object1", normalizedHeaderSha256: "header", kernelNameGlobals: 24 };
  return [{ name: "same-a", ...original }, { name: "same-b", ...original }, { name: "payload-v2", ...original, ...payloadChanges }];
}

test.describe("AdaptiveCpp HCF object reproducibility", () => {
  test("the CLI keeps the CPU host link distinct from the LLVM device compiler", () => {
    const script = fs.readFileSync(path.join(__dirname, "../scripts/native-sycl-inputs.js"), "utf8");
    assert.match(script, /CMAKE_CXX_COMPILER:\[\^=\]\+=/);
    assert.match(script, /runJitCacheIdentity\(hostCxx, flags, source, build, output, repo\)/);
    assert.match(script, /runHcfRepro\(cxx, flags, source, build, output, repo\)/);
  });
  test("the bounded HCF reader extracts a canonical ID and bitcode digest", () => {
    const parsed = parseHcfObject(hcfBytes());
    assert.equal(parsed.id, "123"); assert.equal(parsed.deviceIRBytes, 5);
    assert.match(parsed.objectSha256, /^[a-f0-9]{64}$/); assert.match(parsed.normalizedHeaderSha256, /^[a-f0-9]{64}$/);
  });
  test("marker-like strings inside device bitcode do not create a second HCF record", () => {
    const payload = Buffer.concat([ Buffer.from([ 0x42, 0x43, 0xc0, 0xde ]), Buffer.from("object-id=9\n__acpp_hcf_binary_appendix") ]);
    assert.equal(parseHcfObject(hcfBytes("123", payload)).id, "123");
  });
  test("nested HCF metadata trees retain their single bounded payload range", () => {
    const metadata = "{.images\n{.llvm-ir.global\nvariant=global-module\nformat=llvm-ir\n{.__binary\n}.__binary\n}.llvm-ir.global\n}.images\n{.kernels\n{.kernel\n{.parameters\n}.parameters\n}.kernel\n}.kernels\n";
    const parsed = parseHcfObject(hcfBytes("123", undefined, metadata));
    assert.equal(parsed.id, "123"); assert.equal(parsed.deviceIRBytes, 5);
  });
  test("an appendix outside the declared bitcode payload makes the object ambiguous", () => {
    const unrelated = Buffer.from("junk__acpp_hcf_binary_appendix");
    assert.throws(() => parseHcfObject(Buffer.concat([ hcfBytes(), unrelated ])));
  });
  directoryTest("the object inspector returns multiple top-level records and an empty list without markers", "mom-hcf-multi-", (root) => {
    const multi = path.join(root, "multi.o"), plain = path.join(root, "plain.o");
    fs.writeFileSync(multi, Buffer.concat([ hcfBytes("123"), hcfBytes("456") ])); fs.writeFileSync(plain, Buffer.from("ordinary COFF/ELF object"));
    assert.deepEqual(inspectHcfObjects(multi).map(record => record.id), [ "123", "456" ]);
    assert.deepEqual(inspectHcfObjects(plain), []);
  });
  directoryTest("the object inspector ignores embedded payload markers but rejects malformed top-level markers", "mom-hcf-marker-", (root) => {
    const nested = path.join(root, "nested.o"), malformed = path.join(root, "malformed.o");
    const payload = Buffer.concat([ Buffer.from([ 0x42, 0x43, 0xc0, 0xde ]),
      Buffer.from("__acpp_hcf_binary_appendix") ]);
    fs.writeFileSync(nested, hcfBytes("123", payload)); fs.writeFileSync(malformed, Buffer.concat([ hcfBytes("123"), Buffer.from("__acpp_hcf_binary_appendix") ]));
    assert.deepEqual(inspectHcfObjects(nested).map(record => record.id), [ "123" ]);
    assert.throws(() => inspectHcfObjects(malformed), /no object ID/);
  });
  directoryTest("the selected object union must be nonempty and have unique IDs even for equal payloads", "mom-hcf-union-", (root) => {
    const first = path.join(root, "first.o"), duplicate = path.join(root, "duplicate.o"), empty = path.join(root, "empty.o");
    fs.writeFileSync(first, hcfBytes("123")); fs.copyFileSync(first, duplicate); fs.writeFileSync(empty, Buffer.from("no records"));
    assert.equal(assertUniqueHcfIds([ first, empty ]).length, 1);
    assert.throws(() => assertUniqueHcfIds([ first, duplicate ]), /Duplicate HCF object ID 123/);
    assert.throws(() => assertUniqueHcfIds([ empty ]), /No HCF records/);
    assert.throws(() => assertUniqueHcfIds([]), /empty HCF object file list/);
  });
  directoryTest("per-object HCF record count is bounded", "mom-hcf-count-", (root) => {
    const file = path.join(root, "too-many.o");
    fs.writeFileSync(file, Buffer.concat(Array.from({ length: 4097 }, (_, index) => hcfBytes(String(index + 1)))));
    assert.throws(() => inspectHcfObjects(file), /Excessive HCF record count/);
  });
  test("the HCF reader rejects missing, ambiguous and malformed records", () => {
    assert.throws(() => parseHcfObject(Buffer.from("no HCF")), /Missing or malformed/);
    assert.throws(() => parseHcfObject(Buffer.concat([ hcfBytes(), hcfBytes("456") ])), /multiple records/);
    assert.throws(() => parseHcfObject(hcfBytes("123", undefined, "object-id=456\n")), /one bounded object-id field/);
    assert.throws(() => parseHcfObject(hcfBytes("123", undefined,
      "generator=hipSYCL SSCP\nobject-id=456\ngenerator=hipSYCL SSCP\n")));
    assert.throws(() => parseHcfObject(hcfBytes("0")), /object ID/);
    assert.throws(() => parseHcfObject(hcfBytes("0123")), /canonical/);
    assert.throws(() => parseHcfObject(hcfBytes("123", Buffer.from([ 0, 1, 2, 3 ]))), /LLVM bitcode/);
  });
  test("duplicate metadata and truncated bitcode fail closed", () => {
    assert.throws(() => parseHcfObject(hcfBytes("123", undefined, "size=5\n")), /one bounded size field/);
    const truncated = hcfBytes().subarray(0, hcfBytes().length - 2);
    assert.throws(() => parseHcfObject(truncated), /Truncated HCF payload/);
  });
  test("same-input objects require matching IDs, metadata, bitcode and complete bytes", () => {
    const records = reproRecords({ id: "2", deviceIRSha256: "ir2", objectSha256: "object2", normalizedHeaderSha256: "larger-header" });
    assert.deepEqual(hcfReproFailures(records), []);
    const [ sameA, sameB, changed ] = records; assert.ok(sameA && sameB && changed);
    assert.ok(hcfReproFailures([ sameA, { ...sameB, objectSha256: "different" }, changed ])
      .includes("identical HCF inputs differ in objectSha256"));
  });
  test("changed device content must change both stable ID and complete object", () => {
    const failures = hcfReproFailures(reproRecords({}));
    assert.ok(failures.includes("changed HCF payload did not change id"));
    assert.ok(failures.includes("changed HCF payload did not change deviceIRSha256"));
    assert.ok(failures.includes("changed HCF payload did not change objectSha256"));
  });
  test("the regression requires at least 20 named kernel globals", () => {
    const records = reproRecords({ id: "2", deviceIRSha256: "ir2", objectSha256: "object2" });
    const first = records[0]; assert.ok(first); first.kernelNameGlobals = 19;
    assert.ok(hcfReproFailures(records).includes("HCF fixture emitted fewer than 20 named kernel globals"));
  });
  test("symbol parsing counts unique initialized kernel-name objects only", () => {
    const named = "_Zkernel__acpp_sscp_kernel_name.initialized";
    const line = (index, type, name) =>
      ` ${index}: 0000000000000000 4 ${type} LOCAL DEFAULT 2 ${name}`;
    assert.equal(countHcfKernelGlobals([ line(1, "OBJECT", named), line(2, "OBJECT", named),
      line(3, "FUNC", named), line(4, "OBJECT", "unrelated") ].join("\n")), 1);
    assert.throws(() => countHcfKernelGlobals("x".repeat((1 << 20) + 1)), /Excessive/);
  });
  test("compile plan uses the admitted plugin and namespace with unique compile-only outputs", () => {
    const plans = hcfReproPlan("/build/bin/clang++", [ "-fplugin=/build/plugin.so", "-fpass-plugin=/build/plugin.so",
      "-include", "/source/include/hcf_registration.hpp", "-mllvm", "-acpp-sscp", "-Wl,--threads=4", "--ld-path=/build/ld.lld" ],
    "/source", "/build", "/evidence", "/repo");
    assert.deepEqual(plans.map(plan => [ plan.name, plan.value ]),
      [[ "same-a", 1 ], [ "same-b", 1 ], [ "payload-v2", 2 ]]);
    assert.equal(new Set(plans.map(plan => plan.object)).size, 3);
    assert.equal(new Set(plans.map(plan => plan.depfile)).size, 3);
    const normalizeOutputs = (plan) =>
      plan.args.map(arg => arg === plan.object ? "<object>" : arg === plan.depfile ? "<depfile>" : arg);
    const [ sameA, sameB, payloadV2 ] = plans; assert.ok(sameA && sameB && payloadV2);
    assert.deepEqual(normalizeOutputs(sameA), normalizeOutputs(sameB));
    const normalizePayload = (plan) =>
      normalizeOutputs(plan).map(arg => arg.replace(/^-DHCF_PROOF_VALUE=[12]$/, "-DHCF_PROOF_VALUE=<value>"));
    assert.deepEqual(normalizePayload(sameA), normalizePayload(payloadV2));
    for (const plan of plans) {
      assert.equal(plan.args.filter(arg => arg === "-c").length, 1);
      assert.ok(plan.args.includes("-fplugin=/build/plugin.so")); assert.ok(plan.args.includes("-fpass-plugin=/build/plugin.so"));
      assert.ok(plan.args.includes("-acpp-sscp-hcf-object-id-namespace=acpp-hip"));
      assert.ok(plan.args.includes(`-DHCF_PROOF_VALUE=${plan.value}`));
      assert.ok(plan.args.includes(path.join("/repo", "tests/reference/native-sycl-hcf-repro.cpp")));
      assert.equal(plan.args.some(arg => arg.startsWith("-Wl,") || arg.startsWith("--ld-path=")), false);
      assert.equal(plan.args[plan.args.indexOf("-o") + 1], plan.object);
      assert.equal(plan.args[plan.args.indexOf("-MF") + 1], plan.depfile);
    }
  });
});

const cudaTest = fixtureTests({}, fixture);

test.describe("Pinned static SYCL source admission", { skip: process.platform !== "linux" }, () => {
  const revision = "da2463e45aa90aa36306c45abcfc05b87de51bc6";
  const patch = (gpu) => [ "adaptivecpp-static.patch",
    ...(gpu ? [ "adaptivecpp-jit.patch" ] : []) ]
    .map(name => fs.readFileSync(path.resolve(__dirname, "../runtime", name), "utf8")).join("");
  /** Git input transcripts only; no SDK, compiler, hardware or network. */
  function source(others = "", head = revision, diff = patch(true)) {
    const calls = [];
    const execute = (tool, args) => {
      assert.equal(tool, "git"); calls.push(args);
      if (args.includes("rev-parse")) { return head + "\n"; }
      if (args.includes("diff")) { return diff; }
      assert.ok(args.includes("ls-files")); return others;
    };
    return { calls, execute, admit: () => admitSyclSource("/source", "/output", true, execute) };
  }
  test("the reviewed GPU revision and patches remain admitted", () => { assert.equal(source().admit().revision, revision); });
  test("CPU-only admission needs only the reviewed static patch", () => { const f = source("", revision, patch(false)); assert.equal(admitSyclSource("/source", "/output", false, f.execute).revision, revision); });
  test("patch block ordering and empty context markers retain canonical equivalence", () => {
    const diff = patch(true).split(/(?=^diff --git )/m).filter(Boolean).reverse().join("").replace(/^ $/gm, "");
    assert.equal(source("", revision, diff).admit().revision, revision);
  });
  test("a different upstream revision fails before further queries", () => { const f = source("", "wrong"); assert.throws(f.admit, /pinned AdaptiveCpp/); assert.equal(f.calls.length, 1); });
  test("GPU source cannot borrow CPU-only patch admission", () => { assert.throws(source("", revision, patch(false)).admit, /reviewed/); });
  test("an extra tracked source change remains rejected", () => { assert.throws(source("", revision, patch(true) + "unreviewed change\n").admit, /reviewed/); });
  test("an untracked source header cannot hide behind a matching tracked diff", () => { assert.throws(source("include/shadow.hpp\n").admit, /reviewed/); });
  test("an untracked directory cannot add compiler inputs", () => { assert.throws(source("include/extra/\n").admit, /reviewed/); });
  test("any nonempty untracked transcript fails closed", () => { assert.throws(source("\n").admit, /reviewed/); });
  test("Git queries never request index updates or ignore exclusions", () => {
    const f = source(); f.admit();
    assert.equal(f.calls.length, 3);
    for (const args of f.calls) { assert.ok(args.includes("--no-optional-locks")); assert.equal(args.includes("--exclude-standard"), false); }
    assert.deepEqual(f.calls[2],
      [ "--no-optional-locks", "-C", "/source", "ls-files", "--others", "--directory", "--" ]);
  });
  test("DPC++ source admission applies the same ignored-file boundary", () => {
    const script = fs.readFileSync(path.resolve(__dirname, "../scripts/native-dpcpp-pins.js"), "utf8");
    assert.match(script, /"ls-files", "--others", "--directory", "--"\s*\]\)\.length !== 0/);
    assert.doesNotMatch(script, /"--exclude-standard"/);
  });
  cudaTest("an ignored source file is still visible to the real Git admission query", f => {
    const git = (args) => spawnSync("git", [ "-C", f.root, ...args ], { encoding: "utf8", timeout: 5000 });
    assert.equal(git([ "init", "-q" ]).status, 0);
    fs.writeFileSync(path.join(f.root, ".gitignore"), "lib64/\n*.ignored\n");
    assert.equal(git([ "add", ".gitignore" ]).status, 0);
    fs.writeFileSync(path.join(f.root, "shadow.ignored"), "unreviewed header");
    assert.equal(git([ "ls-files", "--others", "--exclude-standard" ]).stdout, "");
    const baseline = source(), execute = (tool, args) => {
      if (!args.includes("ls-files")) { return baseline.execute(tool, args); }
      const result = git(args.slice(args.indexOf("ls-files")));
      assert.equal(result.status, 0); assert.match(result.stdout, /shadow\.ignored/); return result.stdout;
    };
    assert.throws(() => admitSyclSource(f.root, "/output", true, execute), /reviewed/);
  });
  test("a failed untracked query propagates without retry or admission", () => {
    const f = source(); let attempts = 0;
    assert.throws(() => admitSyclSource("/source", "/output", true, (tool, args) => {
      if (args.includes("ls-files")) { ++attempts; throw new Error("Git query failed"); }
      return f.execute(tool, args);
    }), /Git query failed/);
    assert.equal(attempts, 1);
  });
});

const gpuBackends = [ "cuda", "hip", "cuda-hip" ];
const unusedBackends = [ "OPENCL", "LEVEL_ZERO", "VULKAN" ];

test.describe("AdaptiveCpp GPU runtime cache admission", () => {
  const entry = (key, value) => `WITH_${key}_BACKEND:BOOL=${value}`;
  const combined = [ entry("CUDA", "ON"), entry("ROCM", "ON"), ...unusedBackends.map(key => entry(key, "OFF")) ].join("\n") + "\n";
  const isolatedCuda = combined.replace(entry("ROCM", "ON"), entry("ROCM", "OFF"));
  const isolatedHip = combined.replace(entry("CUDA", "ON"), entry("CUDA", "OFF"));
  const reject = (cache, backends) => assertThrowsEach(backend => validateStaticSyclBackendCache(cache, backend),
    backends, /explicitly selected GPU/);
  test("CUDA and HIP factories accept combined and isolated vendor caches", () => {
    for (const backend of gpuBackends) { assert.doesNotThrow(() => validateStaticSyclBackendCache(combined, backend)); }
    assert.doesNotThrow(() => validateStaticSyclBackendCache(isolatedCuda, "cuda"));
    assert.doesNotThrow(() => validateStaticSyclBackendCache(isolatedHip, "hip"));
  });
  test("the selected vendor cannot be disabled", () => {
    reject(isolatedHip, [ "cuda", "cuda-hip" ]);
    reject(isolatedCuda, [ "hip", "cuda-hip" ]);
  });
  testRows("the other vendor must still have an explicit known cache value", [[ "cuda", "ROCM" ], [ "hip", "CUDA" ]],
    ([ backend, other ]) => {
      for (const value of [ "", entry(other, "unknown") ]) { reject(combined.replace(entry(other, "ON"), value), [ backend ]); }
    });
  testRows("unrelated OpenCL, Level Zero and Vulkan backends remain disabled", () => unusedBackends,
    (key) => reject(combined.replace(entry(key, "OFF"), entry(key, "ON")), gpuBackends));
  test("the OpenMP lane remains CPU-only", () => {
    const cpu = isolatedHip.replace(entry("ROCM", "ON"), entry("ROCM", "OFF"));
    assert.doesNotThrow(() => validateStaticSyclBackendCache(cpu, "omp"));
    reject(combined, [ "omp" ]);
  });
});

hostSuite("Static SYCL pre-main setting isolation", "mom-acpp-init-", local => {
  test.before(() => {
    const patch = fs.readFileSync(path.resolve(__dirname, "../runtime/adaptivecpp-static.patch"), "utf8");
    // Execute the actual removed/added statements, not a second implementation of the fix.
    const statements = (file, side, hunkContext = "") => {
      const block = patch.split("diff --git a/" + file + " b/" + file + "\n")[1]?.split("diff --git ")[0];
      assert.ok(block, file);
      const hunks = block.split(/(?=^@@ )/m).filter(hunk => hunk.startsWith("@@ ")),
        selected = hunkContext ? hunks.filter(hunk => hunk.split("\n", 1)[0]?.includes(hunkContext)) : hunks;
      assert.equal(selected.length, 1, file + (hunkContext ? " " + hunkContext : ""));
      return (selected[0] || "").split("\n").filter(line => line.startsWith(side) && !line.startsWith(side.repeat(3)))
        .map(line => line.slice(1)).join("\n") + "\n";
    };
    for (let mode = 0; mode < 8; ++mode) {
      const snippets = [
        { file: "include/hipSYCL/common/debug.hpp", name: "debug" },
        { file: "src/runtime/kernel_cache.cpp", name: "hcf", hunkContext: "hcf_cache::register_hcf_object" },
        { file: "include/hipSYCL/glue/persistent_runtime.hpp", name: "persistent" },
      ];
      for (const [ index, snippet ] of snippets.entries()) {
        fs.writeFileSync(local(snippet.name + "-setting.inc"),
          statements(snippet.file, mode & (1 << index) ? "+" : "-", snippet.hunkContext));
      }
      compilePrivateFixture(local(), "acpp-initialization.cpp", String(mode), cppWarnings);
    }
  });
  function run(mode, extra = {}) {
    const env = { ...process.env };
    for (const key of Object.keys(env)) { if (/^(ACPP_|HIPSYCL_|MOM_TEST_CONFIG_)/.test(key)) { delete env[key]; } }
    return expectRun(local(mode), [], { env: { ...env, ...extra }, timeout: 5000 }).stdout.trim();
  }
  test("all three pre-main reads must avoid snapshotting worker visibility", () => {
    for (let mode = 0; mode < 7; ++mode) { assert.equal(run(String(mode)), "|2|"); }
    assert.equal(run("7"), "hip|2|");
  });
  testValue("the two fixed reads retain explicit diagnostic values without locking the backend",
    assert.equal, () => run("7", { ACPP_DEBUG_LEVEL: "4", ACPP_HCF_DUMP_DIRECTORY: "/dump" }), "hip|4|/dump");
  test("both reads still use the common settings API, including legacy and configuration lookup", () => {
    assert.equal(run("7", { HIPSYCL_DEBUG_LEVEL: "3", HIPSYCL_HCF_DUMP_DIRECTORY: "/legacy" }), "hip|3|/legacy");
    assert.equal(run("7", { MOM_TEST_CONFIG_DEBUG_LEVEL: "1", MOM_TEST_CONFIG_HCF_DUMP_DIRECTORY: "/config" }), "hip|1|/config");
  });
  test("an invalid debug level retains its compile-time default", () => { assert.equal(run("7", { ACPP_DEBUG_LEVEL: "bad" }), "hip|2|"); });
  testRows("explicit persistence still initializes the runtime, with current, legacy or configuration settings",
    [ "ACPP_PERSISTENT_RUNTIME", "HIPSYCL_PERSISTENT_RUNTIME",
      "MOM_TEST_CONFIG_PERSISTENT_RUNTIME" ], (key) => {
      assert.equal(run("7", { [key]: "1", MOM_TEST_ASSERT_PERSISTENCE: "1" }), "|2|");
      assert.equal(run("7", { [key]: "0", MOM_TEST_ASSERT_PERSISTENCE: "0" }), "hip|2|");
    });
});

test.describe("Static CUDA SDK header/runtime ABI admission", () => {
  cudaTest("matching12.9 headers resolve explicit regular static libraries", f => {
    const r = cudaRuntimeInputs(f.cache, "clang++", f.run);
    assert.equal(r.version, 12090);
    assert.deepEqual(r.libraries, f.libraries);
  });
  cudaTest("preprocessing checks selected headers without loading a GPU driver", f => {
    cudaRuntimeInputs(f.cache, "clang++", f.run);
    assert.deepEqual(f.calls[0], [ "clang++", "-E", "-dM", "-x", "c++", "-I", path.join(f.root, "include"), "-include", "cuda.h", "-include", "cuda_runtime_api.h", "/dev/null" ]);
  });
  for (const macros of [ "", "#define CUDA_VERSION 13020\n#define CUDART_VERSION 13020\n", "#define CUDA_VERSION 12090\n#define CUDART_VERSION 13020\n",
    "#define CUDA_VERSION 13020\n#define CUDART_VERSION 12090\n", "#define CUDA_VERSION 12090\n#define CUDART_VERSION 12090\n#define CUDART_VERSION 12090\n" ]) {
    cudaTest("missing, mixed, newer or ambiguous header macros fail: " + JSON.stringify(macros), f => {
      assert.throws(() => cudaRuntimeInputs(f.cache, "clang++", () => macros), /matching CUDA12.9/);
    });
  }
  cudaTest("missing archive metadata fails before the compiler", f => {
    assert.throws(() => cudaRuntimeInputs("", "clang++", f.run), /static CUDA library/);
    assert.equal(f.calls.length, 0);
  });
  cudaTest("thin archives cannot borrow regular-archive admission", f => {
    fs.writeFileSync(f.libraries[0] || "", "!<thin>\n");
    assert.throws(() => cudaRuntimeInputs(f.cache, "clang++", f.run), /static CUDA library/);
  });
  cudaTest("runtime and support libraries cannot come from different SDK prefixes", f => {
    const file = writeArchive(path.join(f.root, "other/libculibos.a"));
    assert.throws(() => cudaRuntimeInputs(f.cache.replace(f.libraries[1] || "", file), "clang++", f.run), /one SDK/);
  });
  cudaTest("unreviewed archive bytes cannot pass the source-build pin despite valid macros", f => {
    assert.throws(() => admitCudaLibraries(f.libraries), /reviewed 12.9.79/);
  });
  cudaTest("a duplicate archive cannot substitute for the runtime/support pair", f => {
    const runtime = f.libraries[0] || "";
    assert.throws(() => admitCudaLibraries([ runtime, runtime ]), /reviewed 12.9.79/);
  });
});

const hipRoots = { MOM_AOT_ROCM_STATIC_ROOT: "/rocm", MOM_AOT_LLD_ROOT: "/lld",
  ROCM_DEVICE_LIBS_PATH: "/bitcode", MOM_AOT_COMGR_RECEIPT: "/comgr/result.json" };
const plan = (...options) => staticSyclSdkPlan("/src", "/llvm", "/cuda", "/output", 2, ...options);

test.describe("Static SYCL SDK literal recipe and bounded lifecycle", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  const sdkScript = path.resolve(__dirname, "../scripts/build-native-sycl-sdk.js");
  const host = { cc: "/opt/intel/oneapi/compiler/2026.2/bin/icx", cxx: "/opt/intel/oneapi/compiler/2026.2/bin/icpx" };
  test("the SDK recipe hashes the shared HCF probe reader", () => {
    const script = fs.readFileSync(sdkScript, "utf8");
    assert.match(script, /sourceInputs\(repo, \[\], staticSyclRecipeFiles\)/);
    assert.ok(staticSyclRecipeFiles.includes("scripts/native-hcf.js"));
  });
  test("only the requested runtime/compiler targets are built", () => { assert.deepEqual(plan().commands[1]?.slice(-8), [ "acpp-rt", "rt-backend-cuda", "rt-backend-omp", "acpp-common", "acpp-clang", "llvm-to-backend", "llvm-to-host", "llvm-to-ptx" ]); });
  testRows("static runtime archives remain position-independent for the PIE application", () => gpuBackends, (backend) => {
    for (const compilers of [ undefined, host ]) {
      const environment = { MOM_AOT_SYCL_BACKEND: backend, ...hipRoots, ROCM_DEVICE_LIBS_PATH: "/device" };
      const configure = plan(environment, compilers).commands[0] || [];
      assert.ok(configure.includes("-DCMAKE_POSITION_INDEPENDENT_CODE=ON"), backend);
      assert.equal(configure.some(flag => /-no-pie|-fno-pic/i.test(flag)), false);
    }
  });
  test("only the static Linux Intel OpenMP queue opts out of invalid IPO TLS IR", t => {
    const patch = fs.readFileSync(path.resolve(__dirname, "../runtime/adaptivecpp-static.patch"), "utf8"),
      block = patch.match(/^\+ {2}if\(ACPP_STATIC_RUNTIME AND NOT WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM"\)\n(?:\+.*\n)+?\+ {2}endif\(\)/m)?.[0];
    assert.ok(block, "the pinned source patch must carry the narrow Intel/OpenMP IPO workaround");
    assert.match(block, /set_property\(SOURCE omp\/omp_queue\.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-lto\)/);
    const cmake = "/usr/bin/cmake", available = spawnSync(cmake, [ "--version" ], { encoding: "utf8", timeout: 10000, maxBuffer: 32768 });
    if (available.error && "code" in available.error && available.error.code === "ENOENT") { t.skip("CMake is not installed"); return; }
    assert.equal(available.status, 0, available.stderr);
    const root = tempDir(t, "mom-omp-ipo-policy-");
    for (const [ name, staticRuntime, windows, compiler, expected ] of [
      [ "intel-linux-static", "ON", "OFF", "IntelLLVM", "-ipo;-fno-lto" ],
      [ "intel-windows-static", "ON", "ON", "IntelLLVM", "-ipo" ],
      [ "intel-linux-shared", "OFF", "OFF", "IntelLLVM", "-ipo" ],
      [ "clang-linux-static", "ON", "OFF", "Clang", "-ipo" ],
    ]) {
      const source = path.join(root, name || ""), build = path.join(source, "build");
      fs.mkdirSync(source);
      fs.writeFileSync(path.join(source, "CMakeLists.txt"), [
        "cmake_minimum_required(VERSION 3.16)", "project(MomOmpIpoPolicy NONE)",
        `set(ACPP_STATIC_RUNTIME ${staticRuntime})`, `set(WIN32 ${windows})`, `set(CMAKE_CXX_COMPILER_ID ${compiler})`,
        "set_property(SOURCE omp/omp_queue.cpp omp/omp_event.cpp PROPERTY COMPILE_OPTIONS -ipo)",
        block.split("\n").map(line => line.slice(1)).join("\n"),
        "get_source_file_property(queue omp/omp_queue.cpp COMPILE_OPTIONS)",
        "get_source_file_property(other omp/omp_event.cpp COMPILE_OPTIONS)",
        `if(NOT queue STREQUAL "${expected}" OR NOT other STREQUAL "-ipo")`,
        '  message(FATAL_ERROR "IPO workaround escaped its single-source/platform/compiler scope")', "endif()", "",
      ].join("\n"));
      const result = spawnSync(cmake, [ "-S", source, "-B", build ], { encoding: "utf8", timeout: 15000, maxBuffer: 1 << 20 });
      assert.equal(result.status, 0, name + ": " + result.stdout + result.stderr);
    }
  });
  test("the explicit host pair changes CMake compilation but not the LLVM SDK identity", () => {
    const p = plan({}, host), configure = p.commands[0] || [];
    assert.deepEqual(p.hostCompilers, host); assert.equal(p.cxx, host.cxx);
    assertIncludes(configure, [ "-DCMAKE_C_COMPILER=" + host.cc, "-DCMAKE_CXX_COMPILER=" + host.cxx, "-DLLVM_DIR=/llvm/lib/cmake/llvm" ]);
    assert.equal(configure.some(flag => /-flto|INTERPROCEDURAL_OPTIMIZATION/i.test(flag)), false);
  });
  test("the Intel oneAPI host pair statically links shared and module compiler runtimes only", () => {
    const flags = [ "-DCMAKE_SHARED_LINKER_FLAGS=-static-intel", "-DCMAKE_MODULE_LINKER_FLAGS=-static-intel" ];
    for (const compilers of [ host, undefined, { cc: "/llvm/bin/clang", cxx: "/llvm/bin/clang++" },
      { cc: "/toolchain/gcc", cxx: "/toolchain/g++" }, { cc: "/opt/intel/icx", cxx: "/opt/intel/icpx" },
      { cc: host.cc, cxx: "/opt/intel/oneapi/compiler/2026.0/bin/icpx" }]) {
      const configure = plan({}, compilers).commands[0] || [];
      for (const flag of flags) { assert.equal(configure.includes(flag), compilers === host, flag); }
    }
  });
  const select = (output, compilers) => staticSyclSdkPlan("/src", "/llvm", "/cuda", output, 2, {}, compilers);
  compilerSelectionTests(plan, select, 0, {
    bootstrap: "the default bootstrap plan still selects the pinned LLVM compiler pair",
    pair: "host C/C++ compilers are an all-or-nothing literal pair",
    overlap: "output cannot contain or overwrite either selected compiler",
  }, cmakeCompilerPath);
  test("Autoconf compiler names resolve exact tools through PATH, including paths with spaces", { skip: process.platform === "win32" }, t => {
    const root = tempDir(t, "mom-autotools-compilers-");
    const ccDir = path.join(root, "Intel SDK with spaces"), cxxDir = path.join(root, "Intel's SDK with spaces");
    const compilers = {
      cc: writeFile(path.join(ccDir, "mom-test-cc"), "#!/bin/sh\nprintf 'selected-cc\\n'\n", 0o755),
      cxx: writeFile(path.join(cxxDir, "mom-test-cxx"), "#!/bin/sh\nprintf 'selected-cxx\\n'\n", 0o755),
    };
    assert.deepEqual(compilerEnvironment(compilers), { CC: "mom-test-cc", CXX: "mom-test-cxx" });
    const environment = sdkHostEnvironment({ PATH: "/usr/bin:/bin", CC: "ambient", CXX: "ambient", CFLAGS: "bad" }, compilers);
    const pathEntries = (environment["PATH"] || "").split(path.delimiter);
    assert.equal(pathEntries[0], ccDir); assert.equal(pathEntries[1], cxxDir);
    assert.equal(environment["CFLAGS"], undefined);
    verifyCompilerEnvironment(compilers, environment);
    assert.throws(() => verifyCompilerEnvironment(compilers, { ...environment, CC: compilers.cc }), /admitted command names/);
    assert.throws(() => verifyCompilerEnvironment(compilers, { ...environment, CXX: "other-cxx" }), /admitted command names/);
    const autoconf = [
      'command -v "$CC"',
      'ac_compile=\'$CC\'; set X $ac_compile; ac_compiler=$2; eval "$ac_compiler --version"',
      'command -v "$CXX"',
      'ac_compile=\'$CXX\'; set X $ac_compile; ac_compiler=$2; eval "$ac_compiler --version"',
    ].join("\n");
    const result = spawnSync("/bin/sh", [ "-c", autoconf ], { env: { ...process.env, ...environment }, encoding: "utf8", timeout: 5000 });
    assert.equal(result.status, 0, result.stderr);
    assert.deepEqual(result.stdout.trim().split(/\r?\n/),
      [ compilers.cc, "selected-cc", compilers.cxx, "selected-cxx" ]);
    const quoted = spawnSync("/bin/sh", [ "-c", autoconf ], { env: { ...process.env, PATH: "/usr/bin:/bin", CC: "'" + compilers.cc + "'", CXX: "'" + compilers.cxx + "'" }, encoding: "utf8", timeout: 5000 });
    assert.notEqual(quoted.status, 0);
  });
  testRejections("PATH compiler selection rejects ambiguous names and unsafe paths",
    compilerEnvironment, [{ cc: "/one/clang", cxx: "/two/clang" }, { cc: "/one:two/icx", cxx: "/two/icpx" },
      { cc: "/one/bad name", cxx: "/two/icpx" }], /unique safe names/);
  test("selected host command names scrub ambient compiler settings and retain explicit CMake paths", () => {
    const environment = sdkHostEnvironment({ CC: "bad", CXX: "bad", CFLAGS: "bad", CXXFLAGS: "bad", CMAKE_PREFIX_PATH: "bad" }, host);
    assertFields(environment, { CC: "icx", CXX: "icpx", CFLAGS: undefined, CXXFLAGS: undefined, CMAKE_PREFIX_PATH: undefined });
    assert.ok((environment["PATH"] || "").startsWith("/opt/intel"));
  });
  cudaTest("the existing CUDA validator receives CXX as a direct executable path", f => {
    const p = plan({}, host);
    const nested = sdkHostEnvironment({ MOM_AOT_OPENMP_LIBRARY: "/openmp.a" }, host);
    const consumer = staticSyclValidationEnvironment(nested, p.cxx);
    assert.equal(nested["CXX"], "icpx"); assert.equal(consumer["CXX"], host.cxx);
    cudaRuntimeInputs(f.cache, consumer["CXX"] || "", f.run);
    assert.equal(f.calls[0]?.[0], host.cxx);
  });
  cudaTest("selected host compiler versions and hashes are captured together", f => {
    const compilers = { cc: path.join(f.root, "icx"), cxx: path.join(f.root, "icpx") };
    fs.writeFileSync(compilers.cc, "fake icx"); fs.writeFileSync(compilers.cxx, "fake icpx");
    const calls = [], evidence = hostCompilerEvidence(compilers, (command, args, name) => {
      calls.push([ command, ...args, name ]); return command + " version 1\n";
    });
    assert.deepEqual(evidence.versions, { [compilers.cc]: compilers.cc + " version 1", [compilers.cxx]: compilers.cxx + " version 1" });
    assert.deepEqual(evidence.inputs, { [compilers.cc]: fileHash(compilers.cc), [compilers.cxx]: fileHash(compilers.cxx) });
    assert.deepEqual(calls, [[ compilers.cc, "--version", "host-cc-version.log" ], [ compilers.cxx, "--version", "host-cxx-version.log" ]]);
    assert.throws(() => hostCompilerEvidence(compilers, () => "  "), /invalid version/);
    assert.throws(() => hostCompilerEvidence(compilers, () => "clang\0broken"), /invalid version/);
    assert.throws(() => hostCompilerEvidence(compilers, () => "x".repeat((1 << 20) + 1)), /invalid version/);
    assert.throws(() => hostCompilerEvidence(compilers, command => { fs.appendFileSync(command, "changed"); return "compiler version\n"; }), /changed during identity query/);
  });
  test("the CUDA source and actual toolkit lookup use the same explicit prefix", () => { const p = plan().commands[0] || []; assert.ok(p.includes("-DCUDA_TOOLKIT_ROOT_DIR=/cuda")); assert.ok(p.includes("-DCUDAToolkit_ROOT=/cuda")); });
  test("unused GPU backends and accelerated CPU/stdpar features are disabled", () => { const p = plan().commands[0] || []; for (const flag of [ "-DWITH_ROCM_BACKEND=OFF", "-DWITH_OPENCL_BACKEND=OFF", "-DWITH_LEVEL_ZERO_BACKEND=OFF", "-DWITH_VULKAN_BACKEND=OFF", "-DWITH_STDPAR_COMPILER=OFF", "-DWITH_ACCELERATED_CPU=OFF" ]) { assert.ok(p.includes(flag)); } });
  test("the maintained resource generator owns embedded JIT data", () => { assert.ok(plan().commands[0]?.some(flag => flag === "-DACPP_RESOURCE_GENERATOR=" + path.resolve(__dirname, "../scripts/native-resources.js"))); });
  test("static runtime and the SSCP compiler are mandatory", () => { const p = plan().commands[0] || []; assert.ok(p.includes("-DACPP_STATIC_RUNTIME=ON")); assert.ok(p.includes("-DWITH_SSCP_COMPILER=ON")); });
  for (const jobs of [ 0, 17, 1.5, NaN ]) { test("invalid parallelism fails before CMake: " + jobs, () => { assert.throws(() => staticSyclSdkPlan("/src", "/llvm", "/cuda", "/output", jobs), /jobs/); }); }
  test("SDK output cannot enter any source/toolchain root", () => { for (const output of [ "/src", "/src/new", "/llvm/new", "/cuda/new" ]) { assert.throws(() => staticSyclSdkPlan("/src", "/llvm", "/cuda", output, 2), /must not enter/); } });
  test("relative paths never depend on an incidental cwd", () => { assert.throws(() => staticSyclSdkPlan("src", "/llvm", "/cuda", "/output", 2), /absolute/); });
  test("an occupied SDK is not overwritten", { skip: process.platform !== "linux" }, t => { const f = fixture(t); assert.throws(() => buildStaticSyclSdk("/src", "/llvm", "/cuda", f.root, { MOM_AOT_BUILD_ONLY: "1" }), /existing SDKs/); });
  test("ordinary tests cannot accidentally start an SDK build", () => { assert.throws(() => buildStaticSyclSdk("/src", "/llvm", "/cuda", "/output", {}), /BUILD_ONLY/); });
  const stageLog = t => path.join(fixture(t).root, "stage.log");
  const nodeStage = (log, code) => sdkStage([ process.execPath, "-e", code ], log, process.env);
  test("compiler output streams directly to the diagnostic fd", t => {
    const log = stageLog(t); nodeStage(log, 'process.stdout.write("fixture")');
    assert.equal(fs.readFileSync(log, "utf8"), "fixture");
  });
  test("failure preserves its exact output and never retries", t => {
    const log = stageLog(t);
    assert.throws(() => nodeStage(log, 'process.stderr.write("fixture failure"); process.exit(7)'), /inspect.*before retrying/);
    assert.equal(fs.readFileSync(log, "utf8"), "fixture failure");
  });
  cudaTest("failed subprocesses print only a bounded log tail while success remains quiet", f => {
    const limit = 16 * 1024;
    const child = code => spawnSync(process.execPath, [ "-e", code ], { encoding: "utf8", timeout: 10000, maxBuffer: 1 << 17 });
    const stageArgs = (file, code) => `[process.execPath, "-e", ${JSON.stringify(code)}], ${JSON.stringify(file)}, process.env`;
    const log = path.join(f.root, "failed-stage.log"), fullLog = Buffer.concat([ Buffer.alloc(80 * 1024, 0x78), Buffer.from("HIP_PREPROCESS_FAILURE\n") ]);
    const producer = 'process.stderr.write(Buffer.alloc(80 * 1024, 0x78)); process.stderr.write("HIP_PREPROCESS_FAILURE\\n"); process.exit(7);';
    const failure = child(`const {sdkStage}=require(${JSON.stringify(sdkScript)}); try { sdkStage(${stageArgs(log, producer)}); process.exitCode=2; } catch (error) { if (!/inspect.*before retrying/.test(error.message)) process.exitCode=3; }`);
    assert.equal(failure.status, 0, failure.stderr); assert.equal(failure.stdout, "");
    assert.deepEqual(fs.readFileSync(log), fullLog);
    const tail = fullLog.subarray(-limit), header = `[native-sdk] Failed stage; showing last ${limit} of ${fullLog.length} log bytes from ${log}:\n`;
    assert.deepEqual(Buffer.from(failure.stderr), Buffer.concat([ Buffer.from(header), tail ]));

    const successLog = path.join(f.root, "successful-stage.log"), successOutput = "successful stdout and stderr";
    const successProducer = 'process.stdout.write("successful stdout "); process.stderr.write("and stderr");';
    const success = child(`require(${JSON.stringify(sdkScript)}).sdkStage(${stageArgs(successLog, successProducer)});`);
    assert.equal(success.status, 0, success.stderr); assert.equal(success.stdout, ""); assert.equal(success.stderr, "");
    assert.equal(fs.readFileSync(successLog, "utf8"), successOutput);
  });
  test("earlier evidence cannot be overwritten by a repeated stage", t => { const log = stageLog(t); fs.writeFileSync(log, "preserve"); assert.throws(() => nodeStage(log, ""), /EEXIST/); });
  usageTests(sdkScript, [
    [ "CLI rejects missing roots and excess arguments before source/toolchain access",
      [], [ "/src", "/llvm", "/cuda", "/out", "/cc", "/cxx", "", "ignored" ]],
    [ "CLI rejects a one-sided host compiler pair before source access", [ "/src", "/llvm", "/cuda", "/output", "/host/icx" ]],
  ]);
});

test.describe("Combined static CUDA/HIP SDK preserves both backends", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  const env = { MOM_AOT_SYCL_BACKEND: "cuda-hip", ...hipRoots };
  test("the combined profile enables CUDA and HIP rather than replacing one with the other", () => {
    const p = plan(env);
    assert.equal(p.backend, "cuda-hip");
    for (const flag of [ "-DWITH_CUDA_BACKEND=ON", "-DWITH_ROCM_BACKEND=ON" ]) { assert.ok(p.commands[0].includes(flag), flag); }
  });
  test("both runtime backends and device translators are explicit build targets", () => {
    const targets = plan(env).commands[1];
    for (const target of [ "rt-backend-cuda", "rt-backend-hip", "llvm-to-ptx", "llvm-to-amdgpu" ]) { assert.ok(targets.includes(target), target); }
    assert.equal(targets.includes("all"), false);
  });
  testCases([
    [ "the shared runtime does not enable unselected OpenCL/LevelZero/Vulkan backends",
      ...unusedBackends.map(name => `-DWITH_${name}_BACKEND=OFF`) ],
    [ "coinstalled HIPConfig cannot import different headers or a shared HIP runtime",
      "-DCMAKE_DISABLE_FIND_PACKAGE_HIP=ON", "-DROCM_PATH=/rocm", "-DAMDHIP64_LIBRARY=/rocm/lib/libamdhip64.a", "-DHIPRTC_LIBRARY=/rocm/lib/libhiprtc.a" ],
    [ "device bitcode and matching LLD have explicit independent roots", "-DROCM_DEVICE_LIBS_PATH=/bitcode", "-DLLD_DIR=/lld/lib/cmake/lld" ],
  ], (_t, ...flags) => assertIncludes(plan(env).commands[0], flags));
  test("CUDA-only selection remains unchanged even with ROCm variables in the environment", () => {
    const p = plan({ ...env, MOM_AOT_SYCL_BACKEND: "cuda" }); assert.equal(p.hip, undefined); assert.ok(p.commands[0]?.includes("-DWITH_ROCM_BACKEND=OFF"));
    assert.equal(p.commands[1]?.includes("rt-backend-hip"), false);
  });
  testRows("an unsupported or ambiguous backend never falls back to CUDA", [ "all", "cuda-hip-opencl" ],
    (backend) => assert.throws(() => plan({ ...env, MOM_AOT_SYCL_BACKEND: backend }), /backend/));
  for (const name of Object.keys(hipRoots)) {
    testRows("missing or relative combined SDK root fails before configuration: " + name, [ "", "relative" ],
      (value) => assert.throws(() => plan({ ...env, [name]: value }), /absolute/));
  }
  testRows("the output cannot enter any added HIP/compiler/device-library root", [ "/rocm/new", "/lld/new", "/bitcode/new" ],
    (output) => assert.throws(() => staticSyclSdkPlan("/src", "/llvm", "/cuda", output, 2, env), /must not enter/));
  test("SDK roots remain literal argv even when paths contain shell punctuation", () => {
    const p = plan({ ...env, MOM_AOT_ROCM_STATIC_ROOT: "/rocm space;false" }); assert.ok(p.commands[0]?.includes("-DROCM_PATH=/rocm space;false"));
  });
});

test.describe("Separate static HIP SDK", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  const env = { MOM_AOT_SYCL_BACKEND: "hip", ...hipRoots };
  test("the HIP profile explicitly excludes CUDA and includes HIP", () => {
    const p = plan(env); assert.equal(p.backend, "hip"); assert.equal(p.usesCuda, false);
    assert.ok(p.commands[0]?.includes("-DWITH_CUDA_BACKEND=OFF")); assert.ok(p.commands[0]?.includes("-DWITH_ROCM_BACKEND=ON"));
  });
  test("HIP compilation does not look up CUDA libraries or build NVIDIA targets", () => {
    const p = plan(env); assert.equal(p.cache, "");
    assert.equal(p.commands[0]?.some(flag => /^-DCUDA/.test(flag)), false);
    assert.equal(p.commands[1]?.includes("rt-backend-cuda"), false); assert.equal(p.commands[1]?.includes("llvm-to-ptx"), false);
    assert.ok(p.commands[1]?.includes("rt-backend-hip")); assert.ok(p.commands[1]?.includes("llvm-to-amdgpu"));
  });
  test("HIP still requires the same explicit ROCm and compiler inputs as the combined build", () => {
    assertThrowsEach(name => plan({ ...env, [name]: "" }), Object.keys(hipRoots), /absolute/);
    assert.ok(plan(env).commands[0]?.includes("-DCMAKE_DISABLE_FIND_PACKAGE_HIP=ON"));
  });
});

test.describe("Separate NVRTC compiler and CUDA host header ownership", () => {
  function headers(t) {
    const f = fixture(t), compiler = path.join(f.root, "compiler"), runtime = path.join(f.root, "runtime"), output = path.join(f.root, "output");
    fs.mkdirSync(output);
    const api = writeFile(path.join(compiler, "nvrtc.h"), "// newer compiler API\n");
    writeFile(path.join(compiler, "cuda.h"), "#define CUDA_VERSION 13020\n");
    const cuda = writeFile(path.join(runtime, "cuda.h"), "#define CUDA_VERSION 12090\n");
    const pack = path.join(f.root, "device-headers.inc"), requiredHeaders = [ "cuda_runtime.h", "cute/tensor.hpp", "cuda/std/cstdint" ];
    writeFiles(runtime, requiredHeaders.map(name => [ name, "// fixture " + name + "\n" ]));
    const { source, ...metadata } = require("../scripts/native-jit-headers").headerResources(requiredHeaders.map(name => ({ name, data: Buffer.from("modern " + name) })));
    fs.writeFileSync(pack, source); fs.writeFileSync(pack + ".json", JSON.stringify({ ...metadata, requiredHeaders }));
    const select = file => cudaBuildHeaders(compiler, output, file, [ runtime ]);
    return { api, cuda, runtime, output, pack, select, build: () => select(pack), staged: path.join(output, "nvrtc-headers.inc") };
  }
  const headersTest = fixtureTests({}, headers);
  const builtTest = (name, check) => headersTest(name, f => check(f.build(), f));
  builtTest("only nvrtc.h enters the dedicated host API include directory", r => assert.deepEqual(fs.readdirSync(r.include), [ "nvrtc.h" ]));
  builtTest("the newer compiler cuda.h cannot shadow the older runtime header", (r, f) => {
    assert.equal(fs.existsSync(path.join(r.include, "cuda.h")), false);
    assert.match(fs.readFileSync(f.cuda, "utf8"), /12090/);
  });
  builtTest("copied API bytes exactly match the selected compiler", (r, f) => {
    assert.equal(fileHash(path.join(r.include, "nvrtc.h")), fileHash(f.api));
  });
  builtTest("device JIT keeps its independent modern header pack", (_r, f) => assert.equal(fileHash(f.staged), fileHash(f.pack)));
  builtTest("both original API and device-header inputs have content receipts", (r, f) => {
    for (const file of [ f.pack, f.api ]) { assert.equal(r.files[file], fileHash(file), file); }
  });
  headersTest("missing API inputs fail before creating the host include directory", f => {
    fs.unlinkSync(f.api);
    assert.throws(f.build, /ENOENT/);
    assert.equal(fs.existsSync(path.join(f.output, "nvrtc-api")), false);
  });
  headersTest("relative device-header packs cannot resolve through cwd", f => assert.throws(() => f.select("relative.inc"), /absolute/));
  headersTest("non-regular device headers fail without copying a directory", f => assert.throws(() => f.select(f.runtime), /regular file/));
  builtTest("a repeated build never overwrites earlier compiler-header evidence", (_r, f) => assert.throws(f.build, /EEXIST/));
  headersTest("same-SDK fallback still uses the shared bounded header collector", f => {
    const r = f.select(undefined);
    assert.ok(fs.statSync(f.staged).size > 0);
    assert.ok(r.headers);
  });
});

{
  const host = { cc: "/intel/2026.2/bin/icx", cxx: "/intel/2026.2/bin/icpx" };
  const config = () => ({ version: 1,
    sources: { clr: "/sources/clr", hip: "/sources/hip", rocr: "/sources/rocr" },
    tools: { ar: "/usr/bin/x86_64-linux-gnu-ar", cmake: "/usr/bin/cmake", dpkgQuery: "/usr/bin/dpkg-query", git: "/usr/bin/git", llvmObjcopy: "/opt/llvm21-ubuntu24/bin/llvm-objcopy",
      ninja: "/usr/bin/ninja", perl: "/usr/bin/perl", pkgConfig: "/usr/bin/pkgconf", python3: "/usr/bin/python3.12",
      ranlib: "/usr/bin/x86_64-linux-gnu-ranlib", tar: "/usr/bin/tar", xxd: "/usr/bin/xxd" },
    hostCompilers: host, libdrm: "/libdrm", pkgConfigDir: "/libdrm/sdk/lib/pkgconfig",
    dependencies: { drm: "/libdrm/sdk/lib/libdrm.a", drmAmdgpu: "/libdrm/sdk/lib/libdrm_amdgpu.a",
      elf: "/sysroot/root/usr/lib/x86_64-linux-gnu/libelf.a", numa: "/sysroot/root/usr/lib/x86_64-linux-gnu/libnuma.a" }, comgrReceipt: "/comgr/result.json" });
  const llvm = "/llvm-21", comgrPackage = "/comgr/build/lib/cmake/amd_comgr", device = "/amd device libs",
    sdkRoots = { llvm, comgrPackage, device };

  function rejectPatch(t, relative, patch, expected) {
    const root = tempDir(t, "mom-rocm-host-patch-"), original = "unrecognized upstream source\n";
    const source = writeFile(path.join(root, relative), original);
    assert.throws(() => patch(root), expected);
    assert.equal(fs.readFileSync(source, "utf8"), original);
  }

  test.describe("Native original ROCm host-runtime recipe",
    { skip: process.platform !== "linux" ? "requires Linux ROCr and POSIX path semantics" : false }, () => {
      const planTest = fixtureTests({}, () => rocmHostPlan(config(), "/output", 2, sdkRoots));
      test("source pins are exact and source components remain separate", () => {
        assert.deepEqual(pins, { clr: "5b591b2ff64aac4c1c08be879b0d5f89fd713d50", hip: "993b610351d78993091c0057fcf67636169b7467",
          rocr: "4e4d7abeb786e903ac2a46815ae2565de331cbd4" });
        assert.deepEqual(archiveNames, { amdhip64: "libamdhip64.a", hiprtc: "libhiprtc.a", hsa: "libhsa-runtime64.a", hsakmt: "libhsakmt-staticdrm.a" });
        assert.equal(hsakmtInstallArchiveName, "libhsakmt.a");
        assert.deepEqual(xxdPin, { path: "/usr/bin/xxd", package: "xxd", packageVersion: "2:9.1.0016-1ubuntu7.22",
          version: "xxd 2023-10-25 by Juergen Weigert et al." });
      });
      test("Linux SDK consumers restore original ROCm admission inputs before strict receipt readers", () => {
        const paths = { env: {}, runnerTemp: "/fixture/runner-temp" }, state = { pythonArchive: "/fixture/parser.tar" }, parser = { installed: true }, calls = [],
          prepare = vm.runInNewContext("(" + prepareRocmHostAdmission.toString() + ")", {
            provisionRocmHostPackages: actualPaths => { assert.equal(actualPaths, paths); calls.push("packages"); },
            installRocmParserSource: (actualPaths, actualState) => {
              assert.equal(actualPaths, paths); assert.equal(actualState, state); calls.push("parser"); return parser;
            },
          });
        assert.equal(prepare(paths, state), parser);
        assert.deepEqual(calls, [ "packages", "parser" ], "the existing pinned package and parser helpers run in producer order");

        const source = [ "native-ci-linux-rocm.js", "native-ci-linux-release.js" ].map(file => fs.readFileSync(path.join(__dirname, "../scripts", file), "utf8") + "\n/**").join("\n"),
          body = (name) => {
            const start = source.indexOf("function " + name), end = source.indexOf("\n/**", start + 1);
            if (start < 0 || end <= start) { throw new Error(name + " remains a declared CI frontdoor"); }
            return source.slice(start, end);
          };
        const consumers = [
          [ "buildLinuxNativeSdkDescriptor", "restoreLinuxNativeSdkDescriptorInputs(state)", "nativeSdkConfig(config, repo)" ],
          [ "restoreLinuxSdkLineage", "restoreLinuxNativeSdkDescriptorInputs(state)", "auditLinuxNativeSdkDescriptorLineage(state)" ],
        ];
        for (const [ name, restore, admission ] of consumers) {
          const section = body(name), restored = section.indexOf(restore), prepared = section.indexOf("prepareRocmHostAdmission(paths, "), admitted = section.indexOf(admission);
          assert.ok(restored >= 0 && prepared > restored && admitted > prepared,
            name + " prepares original host packages and pinned parser source after restore and before strict reader admission");
        }
        assert.match(body("restoreLinuxNativeDescriptorHandoff"), /const lineage = restoreLinuxSdkLineage\(state, paths\)/);
        assert.match(body("buildLinuxNativeApplication"), /\blineage\b[^}]*\} = restoreLinuxApplicationInputs\(paths\)/);
        assert.match(body("restoreLinuxApplicationInputs"), /const lineage = restoreLinuxSdkLineage\(descriptor, paths\)/);
        assert.match(body("buildRocmHostSdk"), /const parser = prepareRocmHostAdmission\(paths, state\)/,
          "the original producer and strict consumers share the same package/parser preparation path");
        const descriptor = body("buildLinuxNativeSdkDescriptor");
        assert.ok(descriptor.indexOf("provisionOneApi(paths") < descriptor.indexOf("admitLinuxLlvmOutput(paths)") &&
          descriptor.indexOf("admitLinuxLlvmOutput(paths)") < descriptor.indexOf("prepareRocmHostAdmission(paths, state.rocm)"),
        "the descriptor preserves the producer's signed-tool admission before host package preparation");
      });
      test("ROCr xxd generator is pinned, included in PATH and provenance inputs", () => {
        const c = config(), p = rocmHostPlan(c, "/output", 2, sdkRoots);
        assert.equal(validateConfig(c).tools.xxd, xxdPin.path);
        assert.ok(Object.values(p.tools).includes(xxdPin.path));
        assert.ok(hostEnvironment({}, c, p, "/output", llvm)["PATH"]?.split(path.delimiter).includes("/usr/bin"));
        assert.throws(() => validateConfig({ ...c, tools: { ...c.tools, xxd: "/usr/local/bin/xxd" }}),
          /exact pinned roots/);
      });
      test("rejects a combined dependency key before planning the ROCm build", () => {
        const c = config(), { drm, elf, numa } = c.dependencies;
        const dependencies = { elf, numa, "drm,drmAmdgpu": drm };
        assert.throws(() => validateConfig({ ...c, dependencies }), /exact pinned roots/);
      });
      test("ROCr image kernels use the admitted source-built COMGR device libraries", () => {
        const p = rocmHostPlan(config(), "/output", 2, sdkRoots), dollar = "$",
          source = `add_custom_command(OUTPUT ${dollar}{OUTPUT_FILE} COMMAND clang ${dollar}{CLANG_ARG_LIST} DEPENDS ${dollar}{INPUT_FILE})`,
          marker = `COMMAND clang ${dollar}{CLANG_ARG_LIST}`,
          replacement = `COMMAND clang "--rocm-device-lib-path=${dollar}{MOM_ROCM_DEVICE_LIBS_PATH}" ${dollar}{CLANG_ARG_LIST}`;
        assert.equal(p.deviceLibPath, path.join(device, "amdgcn/bitcode"));
        assert.ok(p.commands.rocrConfigure.includes("-DMOM_ROCM_DEVICE_LIBS_PATH=" + p.deviceLibPath));
        const patched = useExplicitRocrDeviceLibPath(source);
        assert.equal(patched, source.replace(marker, replacement));
        assert.ok(patched.includes(replacement));
        assert.ok(!patched.includes("-nogpulib"));
        assert.throws(() => useExplicitRocrDeviceLibPath(source.replace("COMMAND clang", "COMMAND other")), /command has changed/);
        assert.throws(() => rocmHostPlan(config(), "/output", 2, { llvm, comgrPackage }), /device-library roots/);
      });
      directoryTest("preflight compiler temporary directories exist before the first probe", "mom-rocm-host-tmp-", (root) => {
        const temporary = { home: path.join(root, "home"), tmp: path.join(root, "tmp") };
        fs.mkdirSync(temporary.home); fs.mkdirSync(temporary.tmp);
        const output = path.join(root, "output"), p = rocmHostPlan(config(), output, 2, sdkRoots);
        const env = hostEnvironment({}, config(), p, output, llvm, temporary);
        assertFields(env, { HOME: temporary.home, TMPDIR: temporary.tmp });
        assert.ok(fs.statSync(env["HOME"] || "").isDirectory());
        assert.ok(fs.statSync(env["TMPDIR"] || "").isDirectory());
        assert.equal(fs.existsSync(output), false);
      });
      directoryTest("private preflight directories are removed when an input probe fails", "mom-rocm-host-preflight-", (root) => {
        const before = fs.readdirSync(root);
        assert.throws(() => withPrivateBuildDirectories(root, temporary => {
          assert.ok(fs.statSync(temporary.home).isDirectory());
          assert.ok(fs.statSync(temporary.tmp).isDirectory());
          throw new Error("simulated compiler input probe failure");
        }), /simulated compiler input probe failure/);
        assert.deepEqual(fs.readdirSync(root), before);
      });
      planTest("ROCr installs its package exports before CLR/HIP configuration", p => {
        assert.deepEqual(Object.keys(p.commands), [ "rocrConfigure", "rocrBuild", "rocrInstallBinary", "rocrInstallDev", "clrConfigure", "clrBuild", "clrInstallBinary", "clrInstallDev" ]);
        assert.ok(p.commands.rocrInstallDev.includes("dev"));
        assert.ok(p.commands.clrConfigure.includes("-Dhsa-runtime64_DIR=/output/rocr-install/lib/cmake/hsa-runtime64"));
      });
      planTest("all runtime C and C++ sources use Intel while original LLVM remains the ROCm assembler", p => {
        for (const command of [ p.commands.rocrConfigure, p.commands.clrConfigure ]) {
          assertIncludes(command, [
            "-DCMAKE_C_COMPILER=" + host.cc, "-DCMAKE_CXX_COMPILER=" + host.cxx,
            "-DPython3_EXECUTABLE=/usr/bin/python3.12", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DBUILD_SHARED_LIBS=OFF",
          ]);
          assert.ok(!command.includes("-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY"));
        }
        assertIncludes(p.commands.rocrConfigure, [
          "-DHSA_ASSEMBLER=" + llvm + "/bin/clang-21", "-DHSA_OBJCOPY=/opt/llvm21-ubuntu24/bin/llvm-objcopy",
          "-DCMAKE_LIBRARY_ARCHITECTURE=x86_64-linux-gnu", "-DLLVM_DIR=/opt/llvm21-ubuntu24/lib/cmake/llvm",
          "-DClang_DIR=" + path.join(llvm, "lib/cmake/clang"),
        ]);
        assertIncludes(p.commands.clrConfigure, [ "-DHIP_COMMON_DIR=/output/source/hip", "-DHIPCC_BIN_DIR=", "-Damd_comgr_DIR=" + comgrPackage ]);
      });
      planTest("HIP PCH helpers use the image LLVM tool root selected by llvm-objcopy", p => {
        assert.equal(p.imageLlvmRoot, "/opt/llvm21-ubuntu24");
        assert.ok(p.commands.clrConfigure.includes("-DHIP_LLVM_ROOT=" + p.imageLlvmRoot));
      });
      test("HIP PCH source paths are stable while scratch directories remain unique", () => {
        const source = [ "tmp=$tmpdir/hip_pch.$$",
          "$LLVM_DIR/bin/clang -O3 -x hip $tmp/hip_pch.h -E >$tmp/pch_wave32.cui &&",
          "$LLVM_DIR/bin/clang -O3 -x hip $tmp/hip_pch.h -E >$tmp/pch_wave64.cui &&" ].join("\n");
        const patched = useStableHipPchStdin(source);
        assert.match(patched, /^tmp=\$tmpdir\/hip_pch\.\$\$$/m);
        assert.equal(patched.split("-E - <$tmp/hip_pch.h").length - 1, 2);
        assertIncludes(patched, [ "-E - <$tmp/hip_pch.h >$tmp/pch_wave32.cui &&", "-E - <$tmp/hip_pch.h >$tmp/pch_wave64.cui &&" ]);
        assert.throws(() => useStableHipPchStdin(source.replace("pch_wave32", "pch_wave31")), /unexpected preprocessor commands/);
      });
      test("HIP PCH source patch rejects unrecognized exported source without modifying it", t => {
        rejectPatch(t, "hipamd/src/hip_embed_pch.sh", patchExportedHipPchScript, /Pinned exported HIP PCH helper changed/);
      });
      test("ROCr image-kernel source patch rejects unrecognized exported CMake without modifying it", t => {
        rejectPatch(t, "runtime/hsa-runtime/image/blit_src/CMakeLists.txt", patchExportedRocrDeviceLibPath, /Pinned exported ROCr image-kernel CMake source changed/);
      });
      test("ROCr async event loop coalesces adjacent events before assigning KFD ages", t => {
        const source = [
          "      if (hsa_events.size() <= unique_evts) {",
          "        hsa_events.resize(unique_evts + 10);",
          "      }",
          "    HsaEvent** end = std::unique(&hsa_events[0], &hsa_events[0] + unique_evts);",
          "    unique_evts = uint32_t(end - &hsa_events[0]);",
          "    HSAKMT_CALL(hsaKmtWaitOnMultipleEvents_Ext(&hsa_events[0], unique_evts, false, wait_ms, &event_age[0]));",
          "",
        ].join("\n");
        const patched = useCoalescedRocrAsyncEvents(source);
        assert.ok(patched.includes("if (unique_evts && hsa_events[unique_evts - 1] == hsa_event) return true;"));
        assert.ok(!patched.includes("std::unique(&hsa_events[0]"));
        assert.throws(() => useCoalescedRocrAsyncEvents(source.replace("std::unique", "std::remove")), /Unexpected ROCr wait list construction/);
        rejectPatch(t, "runtime/hsa-runtime/core/runtime/runtime.cpp", patchExportedRocrAsyncEvents, /Pinned exported ROCr async event loop changed/);
      });
      planTest("COMGR 3.0 fallback searches the selected build prefix before coinstalled ROCm", p => {
        assertFields(p, { comgrPrefix: "/comgr/build", cmakePrefixPath: "/output/rocr-install;/comgr/build" });
        assertIncludes(p.commands.clrConfigure, [ "-DCMAKE_PREFIX_PATH=" + p.cmakePrefixPath, "-Damd_comgr_DIR=" + comgrPackage ]);
      });
      planTest("CLR uses a receipt-bound private header overlay and upstream runtime/dev install components", p => {
        assert.equal(p.comgrHeaderInclude, "/output/comgr-install-include");
        assert.equal(p.comgrHeader, "/output/comgr-install-include/amd_comgr/amd_comgr.h");
        assert.equal(p.clrCxxFlags, '-I"/output/comgr-install-include" -isystem "/output/gl-include"');
        assert.ok(p.commands.clrConfigure.includes("-DOPENGL_INCLUDE_DIR=/output/gl-include"), "GL headers come from the private overlay, never /usr/include");
        assert.ok(p.commands.clrConfigure.includes("-DCMAKE_CXX_FLAGS=" + p.clrCxxFlags));
        assert.ok(!p.clrCxxFlags.includes("/comgr/"));
        assert.deepEqual(p.commands.clrInstallBinary.slice(-2), [ "--component", "binary" ]);
        assert.deepEqual(p.commands.clrInstallDev.slice(-2), [ "--component", "dev" ]);
        assert.ok(![ ...p.commands.clrInstallBinary, ...p.commands.clrInstallDev ].some(arg => /hipcc|hipconfig/.test(arg)));
      });
      planTest("only original static ROCr and CLR targets are requested", p => {
        assert.deepEqual(p.commands.rocrBuild.slice(-7), [ "--target", "hsa-runtime64_static", "hsakmt", "hsakmt-staticdrm", "--", "-d", "keepdepfile" ]);
        assert.ok(p.commands.clrBuild.includes("amdhip64")); assert.ok(p.commands.clrBuild.includes("hiprtc"));
        assert.equal(Object.values(p.commands).flat().some(arg => /rocminfo|nvidia-smi|--device|qemu|--install.*\/opt\/rocm/.test(arg)), false);
        assert.deepEqual(Object.keys(config().dependencies).sort(), [ "drm", "drmAmdgpu", "elf", "numa" ]);
      });
      test("explicit host dependencies and tools survive as literal argv", () => {
        const c = config(), p = rocmHostPlan(c, "/output with spaces", 2, sdkRoots);
        assertIncludes(p.commands.rocrConfigure, [ "-DLIBELF_LIBRARIES=" + c.dependencies.elf, "-DNUMA=" + c.dependencies.numa ]);
        assert.ok(p.commands.clrConfigure.includes("-DNUMA_LIBRARIES=" + c.dependencies.numa));
        assertIncludes(p.commands.rocrConfigure, [ "-DCMAKE_AR=" + c.tools.ar, "-DCMAKE_RANLIB=" + c.tools.ranlib ]);
        assert.ok(p.commands.clrConfigure.includes('-DCMAKE_CXX_FLAGS=-I"/output with spaces/comgr-install-include" -isystem "/output with spaces/gl-include"'));
        assert.ok(!JSON.stringify([ ...p.commands.rocrConfigure, ...p.commands.clrConfigure ]).includes("=/usr/include"), "no host system header root");
      });
      test("malformed config, shell/list syntax, relative paths and unknown fields fail", () => {
        const { sources, tools } = config();
        for (const change of [
          { extra: true }, { sources: { ...sources, hip: "relative" }}, { sources: { ...sources, clr: "/source;escape" }},
          { tools: { ...tools, old: "/usr/bin/cc" }}, { tools: { ...tools, python3: "/usr/bin/python3" }},
        ]) { assert.throws(() => validateConfig({ ...config(), ...change }), /exact pinned roots/); }
      });
      for (const jobs of [ 0, 17, 1.5, NaN, Infinity ]) {
        test("invalid parallelism fails in the pure plan: " + jobs, () => { assert.throws(() => rocmHostPlan(config(), "/output", jobs), /jobs/); });
      }
      testRejections("output cannot overlap or contain any source or selected input",
        root => rocmHostPlan(config(), root, 2, sdkRoots),
        () => [ "/sources/clr", "/sources/hip", "/sources/rocr", "/comgr/result.json", "/comgr/build",
          comgrPackage, device, path.join(device, "amdgcn/bitcode"), "/opt/llvm21-ubuntu24/lib/cmake/llvm", "/usr/bin", "/" ], /must not overlap/);
      planTest("hostile inherited Git and compiler hooks are removed before commands", p => {
        const env = hostEnvironment({ PATH: "/attacker/bin", GIT_DIR: "/attacker/repo", GIT_CONFIG_GLOBAL: "/attacker/config",
          GIT_CONFIG_NOSYSTEM: "0", GIT_ALTERNATE_OBJECT_DIRECTORIES: "/attacker/objects", CMAKE_TOOLCHAIN_FILE: "/attacker/toolchain",
          CC: "/attacker/cc", CFLAGS: "-DATTACKER" },
        config(), p, "/output", llvm);
        assert.throws(() => hostEnvironment({ PATH: "/usr/bin", PKG_CONFIG_LIBDIR: "/attacker/pkgconfig" }, config(), p, "/output", llvm), /Unset PKG_CONFIG_LIBDIR/);
        assertFields(env, {
          GIT_DIR: undefined, GIT_ALTERNATE_OBJECT_DIRECTORIES: undefined, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1",
          CMAKE_TOOLCHAIN_FILE: undefined, CFLAGS: undefined, PKG_CONFIG_LIBDIR: config().pkgConfigDir, PYTHONDONTWRITEBYTECODE: "1",
        });
        assert.ok(env["PATH"]?.startsWith("/intel/2026.2/bin"));
      });
      planTest("preserves the selected SDK shared-library runtime path", p => {
        const loaderPath = "/opt/ubuntu24-libs";
        const env = hostEnvironment({ LD_LIBRARY_PATH: loaderPath }, config(), p, "/output", llvm);
        assert.equal(env["LD_LIBRARY_PATH"], loaderPath);
      });
    });

  test.describe("Native ROCm OS archive origin evidence", () => {
    test("multiarched dpkg owner matches the explicit package and architecture fields", () => {
      assert.deepEqual(parsePackageOrigin("/usr/lib/x86_64-linux-gnu/libdrm.a",
        "libdrm-dev:amd64: /usr/lib/x86_64-linux-gnu/libdrm.a\n",
        "libdrm-dev\tamd64\t2.4.131-1\tii \n", "a".repeat(64), "libdrm-dev"),
      { path: "/usr/lib/x86_64-linux-gnu/libdrm.a", sha256: "a".repeat(64), package: "libdrm-dev", architecture: "amd64", version: "2.4.131-1", status: "ii" });
    });
    testValue("unqualified package owners remain valid for all-architecture packages",
      assert.equal, () => parsePackageOrigin("/usr/lib/x86_64-linux-gnu/libelf.a", "libelf-dev: /usr/lib/x86_64-linux-gnu/libelf.a",
        "libelf-dev\tall\t0.190-1\tii ", "b".repeat(64), "libelf-dev").architecture, "all");
    test("an architecture-specific owner may be unqualified in dpkg-query", () => {
      assert.deepEqual(parsePackageOrigin("/usr/bin/xxd", "xxd: /usr/bin/xxd",
        "xxd\tamd64\t2:9.1.0016-1ubuntu7.22\tii ", "c".repeat(64), "xxd"),
      { path: "/usr/bin/xxd", sha256: "c".repeat(64), package: "xxd", architecture: "amd64", version: "2:9.1.0016-1ubuntu7.22", status: "ii" });
    });
    test("missing, ambiguous or mismatched package ownership is refused", () => {
      const file = "/usr/lib/libdrm.a", hash = "c".repeat(64);
      assert.throws(() => parsePackageOrigin(file, "", "", hash, "libdrm-dev"), /exactly one/);
      assert.throws(() => parsePackageOrigin(file, "other:amd64: /usr/lib/libdrm.a", "other\tamd64\t1\tii", hash, "libdrm-dev"), /ownership is ambiguous/);
      assert.throws(() => parsePackageOrigin(file, "libdrm-dev:amd64: /usr/lib/libdrm.a", "libdrm-dev\tarm64\t1\tii", hash, "libdrm-dev"), /not installed/);
      assert.throws(() => parsePackageOrigin(file, "libdrm-dev:amd64: /usr/lib/libdrm.a", "libdrm-dev\tamd64\t1\tun", hash, "libdrm-dev"), /not installed/);
    });
  });

  test.describe("Native ROCm CMake dependency guards",
    { skip: process.platform !== "linux" ? "requires Linux CMake output paths" : false }, () => {
      test("compile database depfiles stay within their exact build tree", () => {
        const rows = Array.from({ length: 8 }, (_, i) => ({ directory: "/build", output: `CMakeFiles/runtime/${i}.o` }));
        assert.equal(compileDepfiles("/build", rows)[0], "/build/CMakeFiles/runtime/0.o.d");
        for (const output of [ "../outside.o", "/outside.o", "nested/../escape.o", "bad\\path.o", "x.d", "" ]) {
          const invalid = rows.map(row => ({ ...row })); if (invalid[0]) { invalid[0].output = output; }
          assert.throws(() => compileDepfiles("/build", invalid), /compile output/);
        }
        const duplicate = rows.map(row => ({ ...row })); if (duplicate[1]) { duplicate[1].output = duplicate[0]?.output || ""; }
        assert.throws(() => compileDepfiles("/build", duplicate), /Duplicate/);
        assert.throws(() => compileDepfiles("/build", rows.slice(1)), /compile database/);
      });
      directoryTest("compile database requires every row to use the selected Intel pair", "mom-rocm-host-db-", (root) => {
        const rows = Array.from({ length: 8 }, (_, i) => ({ directory: root, output: `CMakeFiles/runtime/${i}.o`, command: `"${host.cxx}" -c source${i}.cpp` }));
        const file = path.join(root, "compile_commands.json"); fs.writeFileSync(file, JSON.stringify(rows));
        assert.equal(readCompileDatabase(file, root, host).depfiles.length, 8);
        rows[3] = { directory: root, output: "CMakeFiles/runtime/3.o", command: "/usr/bin/g++ -c source3.cpp" }; fs.writeFileSync(file, JSON.stringify(rows));
        assert.throws(() => readCompileDatabase(file, root, host), /selected Intel compiler/);
        for (const define of [ "-DCOMGR_DYN_DLL=0", "-DROCR_DYN_DLL" ]) {
          rows[3] = { directory: root, output: "CMakeFiles/runtime/3.o", command: `"${host.cxx}" ${define} -c source3.cpp` };
          fs.writeFileSync(file, JSON.stringify(rows));
          assert.throws(() => readCompileDatabase(file, root, host), /dynamic DLL lookup shims/);
        }
      });
      testThrows("build-only admission fails before source/tool access",
        () => buildRocmHostRuntime(config(), "/missing/output", {}), /BUILD_ONLY/);
      directoryTest("an existing output is refused without changing its prior evidence", "mom-rocm-host-existing-", (root) => {
        const output = path.join(root, "existing-output"), evidence = path.join(output, "result.json");
        fs.mkdirSync(output); fs.writeFileSync(evidence, "prior receipt\n");
        assert.throws(() => buildRocmHostRuntime(config(), output, { MOM_AOT_BUILD_ONLY: "1" }), /never overwritten/);
        assert.equal(fs.readFileSync(evidence, "utf8"), "prior receipt\n");
        assert.deepEqual(fs.readdirSync(root), [ "existing-output" ]);
      });
      directoryTest("a protected output overlap is refused without creating scratch in that tree", "mom-rocm-host-overlap-", (root) => {
        const protectedRoot = path.join(root, "source"); fs.mkdirSync(protectedRoot);
        const c = config(); c.sources.clr = protectedRoot;
        const output = path.join(protectedRoot, "new-output");
        assert.throws(() => buildRocmHostRuntime(c, output, { MOM_AOT_BUILD_ONLY: "1" }), /overlap/);
        assert.deepEqual(fs.readdirSync(protectedRoot), []);
        assert.equal(fs.existsSync(output), false);
      });
      test("a source-root symlink is rejected before output creation", { skip: process.platform !== "linux" }, t => {
        const root = tempDir(t, "mom-rocm-host-paths-");
        fs.mkdirSync(path.join(root, "real")); fs.symlinkSync(path.join(root, "real"), path.join(root, "source-link"));
        const c = config(); c.sources.clr = path.join(root, "source-link");
        const output = path.join(root, "new-output");
        assert.throws(() => buildRocmHostRuntime(c, output, { MOM_AOT_BUILD_ONLY: "1" }), /canonical directory/);
        assert.equal(fs.existsSync(output), false);
        assert.deepEqual(fs.readdirSync(root).sort(), [ "real", "source-link" ]);
      });
    });

  const sysroot = linuxSysrootRecord({ receiptSha256: linuxSysrootReceiptSha256 });

  /** Exact tiny SDK registry, not enumeration of a real compiler installation. */
  function fixture(t) {
    const root = tempDir(t, "mom-comgr-sdk-");
    const config = path.join(root, "lib/cmake/AMDDeviceLibs/AMDDeviceLibsConfig.cmake"), data = path.join(root, "amdgcn/bitcode");
    fs.mkdirSync(path.dirname(config), { recursive: true }); fs.mkdirSync(data, { recursive: true });
    const names = [ "ocml", "ockl", "opencl", "hip", "asanrtl" ];
    // eslint-disable-next-line no-template-curly-in-string -- Literal upstream CMake variable, not JavaScript interpolation.
    const registry = (values = names) => values.map(name => 'IMPORTED_LOCATION "${AMD_DEVICE_LIBS_PREFIX}/amdgcn/bitcode/' + name + '.bc"').join("\n");
    fs.writeFileSync(config, registry());
    for (const name of names) { fs.writeFileSync(path.join(data, name + ".bc"), "BC:" + name); }
    return { root, config, data, names, registry };
  }

  test.describe("Native COMGR pinned snapshot and literal recipe", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
    const sdkScript = path.resolve(__dirname, "../scripts/build-native-comgr-sdk.js");
    const script = fs.readFileSync(sdkScript, "utf8");
    const host = { cc: "/opt/intel/icx", cxx: "/opt/intel/icpx" };
    const plan = (output = "/output", jobs = 2, compilers) => comgrSdkPlan("/source", "/llvm", "/lld", "/device", output, jobs, compilers);
    test("only pinned upstream COMGR Git objects enter the private source tree", () => {
      assert.equal(plan().commands[0]?.at(-1), "27682a16360e33e37c4f3cc6adf9a620733f8fe1:amd/comgr");
      assert.ok(plan().commands[0]?.includes("--prefix=amd/comgr/"));
      assert.ok(plan().commands[0]?.includes("archive"));
    });
    test("working-tree changes and untracked inputs are never copied", () => { assert.equal(plan().commands.some(args => args.includes("cp") || args.includes("checkout") || args.includes("clone")), false); });
    test("partial source clones cannot silently trigger a network fetch", () => {
      assert.match(script, /env\["GIT_NO_LAZY_FETCH"\] = "1"/); assert.match(script, /env\["GIT_TERMINAL_PROMPT"\] = "0"/);
    });
    test("tar cannot restore foreign ownership or permissions", () => { assert.ok(plan().commands[1]?.includes("--no-same-owner")); assert.ok(plan().commands[1]?.includes("--no-same-permissions")); });
    test("both maintained patches are checked before application", () => {
      const checks = plan().commands.filter(command => command.includes("--check")); assert.equal(checks.length, 2);
      assert.ok(checks[0]?.at(-1)?.endsWith("rocm-comgr-llvm21.patch")); assert.ok(checks[1]?.at(-1)?.endsWith("rocm-comgr-resources.patch"));
    });
    testCases([
      [ "the exact Clang resource header replaces recursive SDK discovery",
        "-DCOMGR_OPENCL_C_HEADER=" + path.join("/llvm", "lib/clang/21/include/opencl-c.h") ],
      [ "native static/resource policy and LLVM static linking cannot be omitted",
        "-DCOMGR_BUILD_SHARED_LIBS=OFF", "-DCOMGR_EMBEDDED_RESOURCES=ON", "-DLLVM_LINK_LLVM_DYLIB=OFF" ],
      [ "unrelated tests and host ROCm package detection are disabled", "-DBUILD_TESTING=OFF", "-DCMAKE_DISABLE_FIND_PACKAGE_ROCM=ON" ],
      [ "host CFLAGS cannot silently make a nonportable native compiler", "-DCMAKE_C_FLAGS=", "-DCMAKE_CXX_FLAGS=", "-DCMAKE_EXE_LINKER_FLAGS=" ],
    ], (_t, ...flags) => assertIncludes(plan().commands[4], flags));
    test("only the original compiler component is built, without install or device execution", () => {
      assert.deepEqual(plan().commands[5]?.slice(-5), [ "--target", "amd_comgr", "--", "-d", "keepdepfile" ]);
      assert.equal(plan().commands.some(command => command.includes("--install") || command.includes("nvidia-smi") || command.includes("docker")), false);
    });
    test("an explicit host pair drives COMGR CMake while LLVM21 paths remain pinned", () => {
      const p = plan("/output", 2, host), configure = p.commands[4] || [];
      assert.deepEqual(p.hostCompilers, host);
      assertIncludes(configure, [
        "-DCMAKE_C_COMPILER=" + host.cc, "-DCMAKE_CXX_COMPILER=" + host.cxx,
        "-DLLVM_DIR=/llvm/lib/cmake/llvm", "-DClang_DIR=/llvm/lib/cmake/clang", "-DLLD_DIR=/lld/lib/cmake/lld",
        "-DCOMGR_OPENCL_C_HEADER=/llvm/lib/clang/21/include/opencl-c.h", "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -ffunction-sections -fdata-sections",
      ]);
      assert.equal(configure.some(flag => /-flto|INTERPROCEDURAL_OPTIMIZATION/i.test(flag)), false);
    });
    test("COMGR uses the shared PATH-safe host command names without changing CMake compiler paths", () => {
      const compilers = { cc: "/Intel SDK/icx", cxx: "/Intel SDK/icpx" }, p = plan("/output", 2, compilers);
      assert.deepEqual(p.compilerEnvironment, { CC: "icx", CXX: "icpx" });
      assert.ok(p.commands[4]?.includes("-DCMAKE_C_COMPILER=" + compilers.cc));
      assert.ok(p.commands[4]?.includes("-DCMAKE_CXX_COMPILER=" + compilers.cxx));
    });
    compilerSelectionTests(plan, (output, compilers) => plan(output, 2, compilers), 4, {
      bootstrap: "default COMGR bootstrap compilers remain the selected LLVM Clang21 pair",
      pair: "host compiler overrides require two absolute literal paths",
      overlap: "output cannot overlap a selected host compiler",
    });
    test("host selection leaves the embedded Clang identity check intact", () => {
      assert.match(script, /version !== "21\.1\.8"/); assert.match(script, /clang version 21\\\.1\\\.8/);
    });
    test("producer receipts bind the shared host environment and LLVM admission helpers", () => {
      assertIncludes(recipeFiles, [ "scripts/build-native-sycl-sdk.js", "scripts/build-environment.js", "scripts/native-jit-link.js", "scripts/native-audit.js" ]);
      assert.match(script, /verifyCompilerEnvironment\(plan\.hostCompilers, env\)/);
    });
    for (const jobs of [ 0, 17, 1.5, NaN ]) { test("invalid jobs fail before SDK access: " + jobs, () => { assert.throws(() => plan("/output", jobs), /jobs/); }); }
    test("source and all selected SDK roots reject nested output", () => { for (const root of [ "/source", "/llvm", "/lld", "/device" ]) { assert.throws(() => plan(root), /must not enter/); assert.throws(() => plan(root + "/build"), /must not enter/); } });
    test("relative paths never fall back to cwd", () => { assert.throws(() => comgrSdkPlan("relative", "/llvm", "/lld", "/device", "/output", 2), /absolute/); });
    test("paths with spaces and shell punctuation stay literal arguments", () => { assert.ok(comgrSdkPlan("/source space;false", "/llvm", "/lld", "/device", "/output", 2).commands[0]?.includes("/source space;false")); });
    test("build-only admission is required before reading a source tree", () => { assert.throws(() => buildComgrSdk("/missing", "/missing", "/missing", "/missing", "/new", {}), /BUILD_ONLY/); });
    test("existing evidence is never overwritten", { skip: process.platform !== "linux" || process.arch !== "x64" }, t => { const f = fixture(t); assert.throws(() => buildComgrSdk("/missing", "/missing", "/missing", "/missing", f.root, { MOM_AOT_BUILD_ONLY: "1" }), /never overwritten/); });
    usageTests(sdkScript, [
      [ "CLI arity fails without starting tools or changing output", []],
      [ "CLI rejects a one-sided host compiler pair before source access", [ "/source", "/llvm", "/lld", "/device", "/output", "/host/icx" ]],
    ]);
  });

  test.describe("COMGR and AdaptiveCpp compiler SDK identity", () => {
    test("a matching explicit LLVM/LLD/device package is accepted", t => {
      const f = component(t), c = comgrSdkInputs(f.receipt);
      verifyComgrSdkSelection(c, f.record.sdkRoots.llvm, f.record.sdkRoots.lld, f.data, "21.1.8");
    });
    for (const selected of [ "llvm", "lld", "device", "version" ]) {
      test("a different SDK is not accepted from equal-looking headers: " + selected, t => {
        const f = component(t), c = comgrSdkInputs(f.receipt);
        assert.throws(() => verifyComgrSdkSelection(c, selected === "llvm" ? f.root : f.record.sdkRoots.llvm,
          selected === "lld" ? f.root : f.record.sdkRoots.lld, selected === "device" ? f.root : f.data,
          selected === "version" ? "22.0.0" : "21.1.8"), /same LLVM\/LLD\/device SDKs/);
      });
    }
  });

  test.describe("Native COMGR embedded device-library content", () => {
    test("all imported bitcode files and the registry get content hashes", t => { const f = fixture(t), r = comgrDeviceInputs(f.root); assert.equal(Object.keys(r).length, 6); assert.equal(r[f.config], fileHash(f.config)); });
    test("unreferenced files are not recursively inventoried", t => { const f = fixture(t); fs.mkdirSync(path.join(f.data, "unrelated")); assert.equal(Object.keys(comgrDeviceInputs(f.root)).length, 6); });
    for (const name of [ "ocml", "ockl", "opencl", "hip", "asanrtl" ]) {
      test("missing required builtin fails before CMake: " + name, t => { const f = fixture(t); fs.writeFileSync(f.config, f.registry(f.names.filter(value => value !== name))); assert.throws(() => comgrDeviceInputs(f.root), /Incomplete/); });
    }
    test("duplicate imported names are ambiguous", t => { const f = fixture(t); fs.writeFileSync(f.config, f.registry([ ...f.names, "hip" ])); assert.throws(() => comgrDeviceInputs(f.root), /ambiguous/); });
    test("a missing selected library cannot pass from the registry alone", t => { const f = fixture(t); fs.unlinkSync(path.join(f.data, "hip.bc")); assert.throws(() => comgrDeviceInputs(f.root), /ENOENT/); });
    test("directories cannot impersonate bitcode files", t => { const f = fixture(t), file = path.join(f.data, "hip.bc"); fs.unlinkSync(file); fs.mkdirSync(file); assert.throws(() => comgrDeviceInputs(f.root), /regular file/); });
    test("backdated bitcode changes still alter content receipts", t => { const f = fixture(t), before = comgrDeviceInputs(f.root), file = path.join(f.data, "hip.bc"); fs.writeFileSync(file, "changed"); fs.utimesSync(file, 1, 1); assert.notDeepEqual(comgrDeviceInputs(f.root), before); });
    test("relative and excessive registries fail before arbitrary traversal", t => { const f = fixture(t); assert.throws(() => comgrDeviceInputs("relative"), /absolute/); fs.truncateSync(f.config, (1 << 20) + 1); assert.throws(() => comgrDeviceInputs(f.root), /excessive/); });
    test("parent-like names cannot escape the selected bitcode root", t => { const f = fixture(t); fs.writeFileSync(f.config, f.registry([ ...f.names, "..evil" ])); assert.throws(() => comgrDeviceInputs(f.root), /ambiguous/); });
    test("new SDK bitcode members enter the receipt when the registry selects them", t => { const f = fixture(t); fs.writeFileSync(path.join(f.data, "new.bc"), "new"); fs.writeFileSync(f.config, f.registry([ ...f.names, "new" ])); assert.equal(Object.keys(comgrDeviceInputs(f.root)).length, 7); });
  });

  test.describe("Native COMGR CMake dependency output admission", { skip: process.platform !== "linux" }, () => {
    const rows = (absolute = false) => Array.from({ length: 10 }, (_, i) => ({ directory: "/build", output: (absolute ? "/build/" : "") + `CMakeFiles/comgr/${i}.o` }));
    test("relative CMake outputs remain admitted", () => { assert.equal(comgrDependencies("/build", rows())[0], "/build/CMakeFiles/comgr/0.o.d"); });
    test("absolute CMake outputs map to identical dependency paths", () => { assert.deepEqual(comgrDependencies("/build", rows(true)), comgrDependencies("/build", rows())); });
    test("mixed absolute and relative forms describe the same build", () => { const entries = rows(); if (entries[0]) { entries[0].output = "/build/" + entries[0].output; } assert.deepEqual(comgrDependencies("/build", entries), comgrDependencies("/build", rows())); });
    for (const output of [ "/other/file.o", "/build-other/file.o", "../file.o", "nested/../file.o", "./file.o", "file\\name.o", "bad\nname.o", "bad\0name.o", "file.d", "" ]) {
      test("unsafe or non-object output is rejected: " + JSON.stringify(output), () => { const entries = rows(); if (entries[0]) { entries[0].output = output; } assert.throws(() => comgrDependencies("/build", entries), /COMGR/); });
    }
    test("objects from a different command directory fail", () => { const entries = rows(); if (entries[0]) { entries[0].directory = "/other"; } assert.throws(() => comgrDependencies("/build", entries), /COMGR/); });
    test("duplicate output aliases cannot disguise a missing translation unit", () => { const entries = rows(); if (entries[1]) { entries[1].output = "/build/CMakeFiles/comgr/0.o"; } assert.throws(() => comgrDependencies("/build", entries), /Duplicate/); });
    test("missing or excessive command graphs fail before dependency reads", () => { for (const entries of [ null, {}, [], rows().slice(1), Array(129).fill({}) ]) { assert.throws(() => comgrDependencies("/build", entries), /Invalid/); } });
  });

  /** Tiny, locally trusted producer fixture; never a real SDK or executable compiler. */
  function component(t) {
    const f = fixture(t), archive = path.join(f.root, "build/libamd_comgr.a"), header = path.join(f.root, "build/include/amd_comgr.h");
    const snapshot = path.join(f.root, "source"), receipt = path.join(f.root, "result.json"), sdkRoots = { llvm: path.join(f.root, "llvm"), lld: path.join(f.root, "lld"), device: f.root };
    const license = path.join(snapshot, "amd/comgr/LICENSE.txt"), notices = path.join(snapshot, "amd/comgr/NOTICES.txt");
    fs.mkdirSync(path.dirname(header), { recursive: true }); fs.mkdirSync(path.dirname(license), { recursive: true });
    for (const dir of [ sdkRoots.llvm, sdkRoots.lld ]) { fs.mkdirSync(dir); }
    fs.writeFileSync(archive, "!<arch>\nfixture"); fs.writeFileSync(header, "fixture header");
    fs.writeFileSync(license, "fixture license"); fs.writeFileSync(notices, "fixture notices");
    const dependency = path.join(sdkRoots.llvm, "dependency.h"); fs.writeFileSync(dependency, "fixture SDK input");
    const record = { version: 1, revision, llvmVersion: "21.1.8", archive, header, sha256: fileHash(archive), headerSha256: fileHash(header),
      license, notices, sdkRoots, sdkInputs: { [f.config]: fileHash(f.config) }, dependencies: { [dependency]: fileHash(dependency) },
      sourceState: sourceInputs(snapshot, [ "amd/comgr" ], []), recipe: sourceInputs(path.resolve(__dirname, ".."), [], recipeFiles),
      sysroot, buildOnly: true, publicationQualified: false };
    const write = () => fs.writeFileSync(receipt, JSON.stringify(record)); write();
    return { ...f, receipt, record, write, dependency, archive, header };
  }

  test.describe("Source-built COMGR SDK receipt consumption", () => {
    test("returns the exact source-built archive, header and dependency closure", t => {
      const f = component(t), r = comgrSdkInputs(f.receipt);
      assert.equal(r.archive, f.archive); assert.equal(r.header, f.header); assert.equal(r.files[f.dependency], fileHash(f.dependency));
      assert.equal(r.files[f.receipt], fileHash(f.receipt)); assert.equal(r.files[path.resolve(__dirname, "../runtime/rocm-comgr-resources.patch")], fileHash(path.resolve(__dirname, "../runtime/rocm-comgr-resources.patch")));
    });
    test("relative receipts cannot be selected through cwd", () => { assert.throws(() => comgrSdkInputs("relative.json"), /absolute/); });
    const invalid = [[ "revision", "wrong" ], [ "llvmVersion", "22.0.0" ], [ "buildOnly", false ], [ "publicationQualified", true ]];
    const edit = mutate => f => {
      mutate(f.record, f);
      f.write();
    };
    rejectChanges(component, f => comgrSdkInputs(f.receipt), [
      ...invalid.map(([ key, value ]) => [ "mismatched producer identity is rejected: " + key,
        /pinned source/, edit(record => Reflect.set(record, key, value)) ]),
      [ "an archive path outside the producer cannot masquerade as its output", /pinned source/,
        edit((record, f) => { record.archive = path.join(f.root, "other.a"); }) ],
      [ "changed archive bytes are not admitted from an old digest", /archive\/header/, f => fs.appendFileSync(f.archive, "changed") ],
      [ "changed generated API headers are rejected", /archive\/header/, f => fs.appendFileSync(f.header, "changed") ],
      [ "thin archives cannot borrow source-build provenance", /archive\/header/, edit((record, f) => {
        fs.writeFileSync(f.archive, "!<thin>\n");
        record.sha256 = fileHash(f.archive);
      }) ],
      [ "a backdated SDK dependency change invalidates admission", /SDK dependency changed/, f => {
        fs.writeFileSync(f.dependency, "changed");
        fs.utimesSync(f.dependency, 1, 1);
      } ],
      [ "an omitted dependency map is not complete provenance", /dependency receipt/, edit(record => { record.dependencies = {}; }) ],
      [ "a changed patched source is not admitted from timestamps", /patched source/, f => fs.appendFileSync(f.record.license, "changed") ],
      [ "changed producer recipes demand a fresh build, never restamping", /producer recipe/,
        edit(record => { record.recipe.graph[recipeFiles[0] || ""] = "0".repeat(64); }) ],
      [ "relative SDK roots cannot escape explicit compiler selection", /pinned source/, edit(record => { record.sdkRoots.llvm = "relative"; }) ],
    ]);
    testThrows("HIP consumers reject a missing source receipt before starting tools",
      () => staticSyclInputs("/missing", "/missing", "/missing", "hip", {}), /MOM_AOT_COMGR_RECEIPT/);
    test("the verified component replaces the prefix archive without mutating an SDK", t => {
      const f = component(t), sdk = path.join(f.root, "rocm"), include = path.join(sdk, "include/hip"), lib = path.join(sdk, "lib");
      fs.mkdirSync(include, { recursive: true }); fs.mkdirSync(path.join(lib, "cmake/hsa-runtime64"),
        { recursive: true });
      for (const name of [ "hip_runtime_api.h", "hiprtc.h" ]) { fs.writeFileSync(path.join(include, name), "fixture"); }
      for (const name of [ "amdhip64", "hiprtc", "hsakmt-staticdrm", "elf", "drm_amdgpu", "drm", "numa", "hsa-runtime64" ]) {
        fs.writeFileSync(path.join(lib, "lib" + name + ".a"), "!<arch>\n");
      }
      fs.writeFileSync(path.join(lib, "cmake/hsa-runtime64/hsacore.so.link"), "hsa_a = hsa_b;\n");
      const selected = rocmInputs(sdk, f.receipt); assert.ok(selected.libraries.includes(f.archive));
      assert.equal(fs.existsSync(path.join(lib, "libamd_comgr.a")), false); assert.equal(selected.comgr?.files[f.receipt], fileHash(f.receipt));
    });
  });

  const archive = "/component/build/libamd_comgr.a", receipt = "/component/result.json", sha = "a".repeat(64), receiptSha = "b".repeat(64);
  function fixture_2() {
    const comgr = { archive, receipt, sha256: sha, receiptSha256: receiptSha };
    const graph = { comgr, sdkInputs: { [archive]: sha, [receipt]: receiptSha }}, sdk = { libraries: [ archive ], links: []};
    const component = { archive, receipt, header: "/component/build/include/amd_comgr.h", llvmVersion: "21.1.8",
      roots: { llvm: "/llvm", lld: "/lld", device: "/device" }, files: { [archive]: sha, [receipt]: receiptSha }};
    const read = () => component;
    const admit = () => nativeComgrLinkInputs(graph, sdk, read);
    return { comgr, graph, sdk, component, read, admit };
  }

  const linkTest = fixtureTests({}, fixture_2);

  test.describe("Native final-link COMGR producer handoff", () => {
    linkTest("the source-receipted consumed archive binds the final library", f => assert.deepEqual(f.admit(), f.comgr));
    testCases([
      [ "an archive in explicit link tokens is equally valid", archive ],
      [ "literal linker archive groups preserve the same unique input", "-Wl,--whole-archive," + archive + ",--no-whole-archive" ],
    ], (_t, link) => {
      const f = fixture_2();
      f.sdk.libraries = [];
      f.sdk.links = [ link ];
      assert.deepEqual(f.admit(), f.comgr);
    });
    test("a bare legacy graph cannot bypass producer admission", () => { assert.throws(() => nativeComgrLinkInputs({}, {}, () => { throw Error("must not read"); }), /complete COMGR/); });
    for (const key of [ "receipt", "archive", "sha256", "receiptSha256" ]) {
      linkTest("an incomplete claim fails before filesystem access: " + key, f => {
        Reflect.deleteProperty(f.comgr, key);
        assert.throws(() => nativeComgrLinkInputs(f.graph, f.sdk, () => { throw Error("must not read"); }), /complete COMGR/);
      });
    }
    rejectChanges(fixture_2, f => f.admit(), [
      [ "a profile cannot use one producer and name another final prefix", /source-receipted/,
        f => { f.sdk.libraries = [ "/old/sdk/libamd_comgr.a" ]; } ],
      [ "unresolved short-library flags are not an exact final archive", /source-receipted/,
        f => Object.assign(f.sdk, { libraries: [], links: [ "-lamd_comgr" ]}) ],
      [ "duplicate archive paths are not one selected compiler component", /exactly/, f => f.sdk.links.push(archive) ],
      [ "a different archive cannot hide inside a literal linker group", /exactly/,
        f => f.sdk.links.push("-Wl,--whole-archive,/old/libamd_comgr.a,--no-whole-archive") ],
      [ "changed producer archive bytes invalidate a graph's old claim", /provenance/, f => { f.component.files[archive] = "c".repeat(64); } ],
      [ "changed producer metadata cannot be restamped at final link", /provenance/, f => { f.component.files[receipt] = "c".repeat(64); } ],
      [ "an unconsumed archive is not made valid by a correct filename", /consumed SDK/, f => Reflect.deleteProperty(f.graph.sdkInputs, archive) ],
      [ "unconsumed producer metadata cannot be claimed after compiling the graph", /consumed SDK/,
        f => Reflect.deleteProperty(f.graph.sdkInputs, receipt) ],
    ]);
    linkTest("producer admission failure propagates, without a legacy fallback", f => {
      const stale = () => { throw Error("stale producer"); };
      assert.throws(() => nativeComgrLinkInputs(f.graph, f.sdk, stale), /stale producer/);
    });
    linkTest("malformed final-link data is not interpreted as compiler arguments", f => {
      assert.throws(() => nativeComgrLinkInputs(f.graph, { libraries: null, links: []}, f.read), /complete COMGR/);
    });
  });
}
