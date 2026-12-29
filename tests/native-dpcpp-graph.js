"use strict";

const { test, assert, fs, path, repo, assertIncludes, assertMatches, assertRows, assertThrowsEach, checkBuildGate,
  directoryTest, expectRun, mkdir, plainTempDir, rejectCases, sha256, sourceTests, testCases, testRejections,
  testRows, testThrows, testValue, writeFile, assertProperties, spawnSync, assertFields, fileHashes, fixtureTests,
  readJson, sha256: digest, tempDir, withSymlinkSwap, rejectChanges, mockFileOpen,
  checkReadFailure } = require("./common/host-test");
const { dpcppGpuFlags, dpcppCudaPtxFlags, dpcppUniquePrefixFlags, dpcppSourceFlags, dpcppDeviceLinkFlags,
  gpuGeneratedInputs, syclSources, portableOpenclTranslatorFlags, combinedGpuTargets, pearlhashSource,
  pearlhashV4Source, dpcppV4Sources, dpcppSm120aArgs } = require("../scripts/native-gpu-build");
const { runInNewContext } = require("node:vm");
const { buildInputs, oneapiCompilerPath, admitOneapiCompiler, verifyOneapiCompiler, sourceCompiler, deviceLinkArgs,
  cudaDeviceLinkSetup, dpcppCompileCommands, deviceRegistrationArgs,
  deviceRegistrationImports } = require("../scripts/build-native-gpu");
const { fileHash, buildFileInputs, nativeSourceInputs, buildPathsOverlap, walk, sourceInputs, verifySourceInputs,
  readBuildJson, readBuildText, hasExactBuildFields, requireBuildFields, hasBuildDirectoryEntries,
  canonicalBuildFile, readCanonicalBuildJson, verifyStableBuildJson, buildDependencies, completeBuildInputs,
  isSha256, isUuid, hasControlChar, isRecord, sha256Text, writeJsonExclusive, safeAbsolutePath, regularInputFile,
  validateNamedTools, runLoggedSdkStage, checkManagedRoot, regularFileSnapshot, verifyFileSnapshot,
  freezeDirectoryTree } = require("../scripts/build-source-inputs");
const { nativeGpuLinkArgs, nativeApplicationInputs, nativeApplicationBuildInputs, nativeApplicationCudaImages,
  verifyCudaImageReceiptInputs } = require("../scripts/build-native-application");

const read = file => fs.readFileSync(path.join(repo, file), "utf8");
const gyp = read("binding.gyp"), wrapper = read("scripts/cxx-combined.sh");
const builderPath = path.join(repo, "scripts/build-native-gpu.js");
const builder = fs.readFileSync(builderPath, "utf8");
const flags = dpcppGpuFlags(gyp), sources = syclSources(gyp);
const profiles = [ "oneapi", "dpcpp", "dpcpp-opencl" ];
const nvidiaFlags = "-fsycl -DMOM_SYCL_HAS_CUDA";
const split = "-fsycl-device-code-split=per_kernel";
const singleObject = [ path.resolve("/build/1.o") ], deviceImage = path.resolve("/build/device.o");

function checkLinkFlags(args, required, forbidden) {
  assertIncludes(args, required);
  assert.doesNotMatch(args.join(" "), forbidden);
}

test.describe("Native portable OpenCL maintained compilation policy", () => {
  const flags = dpcppGpuFlags(gyp, "dpcpp-opencl");
  const translator = portableOpenclTranslatorFlags(wrapper);
  for (const flag of [ "-DMOM_SYCL_PORTABLE_OPENCL", "-DMOM_NEXAPOW_PORTABLE_FIELD32", "-fno-sycl-rdc",
    "-fsycl-device-code-split=per_kernel", "-fno-sycl-instrument-device-code", "-ffp-contract=off" ]) {
    test(`retains the original ${flag} control`, () => { assert.ok(flags.includes(flag)); });
  }
  testValue("the portable image cannot acquire vendor-only compilation definitions",
    assert.doesNotMatch, () => flags.join(" "), /ESIMD|HAS_CUDA|HAS_HIP|SYCL_NATIVE_FIELD|nvidia_gpu/);
  test("OpenCL does not depend on a CUDA architecture default", () => {
    assert.deepEqual(dpcppGpuFlags(gyp.replace('"mom_cuda_arch%"', '"unrelated"'), "dpcpp-opencl"), flags);
  });
  testValue("the actual wrapper supplies the same translator flags, without executing shell",
    assert.deepEqual, () => translator, [ "-Xspirv-translator=spir64", "--spirv-max-version=1.3", "-Xspirv-translator=spir64",
      "--spirv-ext=-SPV_INTEL_memory_access_aliasing,-SPV_INTEL_subgroups,-SPV_KHR_expect_assume,-SPV_KHR_linkonce_odr" ]);
  test("intentional maintained translator changes propagate instead of a second fixed flag list", () => {
    assert.ok(portableOpenclTranslatorFlags(wrapper.replace("--spirv-max-version=1.3", "--spirv-max-version=1.4")).includes("--spirv-max-version=1.4"));
  });
  const version = "--spirv-max-version=1.3", extensions = translator[3] || "";
  rejectCases(portableOpenclTranslatorFlags, /translator policy/, [
    [ "a missing or duplicated portable block cannot borrow another compiler's settings",
      wrapper.replace(" = dpcpp-opencl ]; then", " = other ]; then"), wrapper + "\n" + wrapper ],
    [ "both translator restrictions are mandatory, not optional empty array defaults",
      wrapper.replace(version, ""), wrapper.replace(extensions, "") ],
    [ "duplicate restriction keys cannot masquerade as the complete policy", wrapper.replace(extensions, version) ],
    [ "unresolved shell expressions and unrelated options are never evaluated or forwarded",
      ...[ "$(touch /tmp/forbidden)", "$SDK", "--plugin=unrelated", '"--spirv-max-version=1.3"' ].map(value => wrapper.replace(version, value)) ],
  ]);
  test("portable native builds need only the pinned SDK and output, never CUDA headers", () => {
    const env = { MOM_AOT_DPCPP_PROFILE: "dpcpp-opencl" };
    assert.deepEqual(buildInputs(env, [ path.resolve("/sdk"), path.resolve("/output") ]),
      { sdk: path.resolve("/sdk"), output: path.resolve("/output"), cuda: undefined, nvrtc: undefined, headers: undefined });
  });
  test("final linking preserves no-RDC and translator controls without compile-only IR embedding", () => {
    const link = (...extra) => deviceLinkArgs(gyp, undefined, [ path.resolve("/object.o") ], path.resolve("/device.o"), "dpcpp-opencl", ...extra);
    checkLinkFlags(link(wrapper), [ "-fno-sycl-rdc", "-fno-sycl-instrument-device-code", split, ...translator ], /embed-ir|(?:^| )-D|cuda|nvidia/);
    assert.throws(() => link(), /translator policy/);
  });
});

/** A minimal source graph preserves gyp's actual field layout, not executable Python. */
function fixture(values = [ nvidiaFlags + " -fsycl-targets=<(mom_cuda_arch)" ], architecture = "nvidia_gpu_sm_80") {
  return JSON.stringify({ variables: { "mom_cuda_arch%": architecture }, targets: [{ target_name: "sycl", sources,
    conditions: [[ "mom_sycl_impl=='dpcpp-cuda'", { "cflags+": values }]]}]});
}

function extraCondition(graph, condition, flags = [ nvidiaFlags ]) {
  const table = JSON.parse(graph.replace(/^[ \t]*#.*$/gm, ""));
  const sycl = table.targets.find(target => target.target_name === "sycl");
  sycl.conditions.push([ condition, { "cflags+": flags }]);
  return JSON.stringify(table);
}

test.describe("Native DPC++ maintained algorithm build profile", () => {
  test("the complete maintained source graph is reused", () => {
    assert.equal(sources.length, 22); assert.ok(sources.includes("sycl/c30/c30.cpp")); assert.ok(sources.includes("sycl/pearlhash/pearlhash.cpp"));
  });
  test("the actual NVIDIA profile retains SYCL device compilation", () => { assert.ok(flags.includes("-fsycl")); });
  test("the actual NVIDIA profile preserves strict floating-point behavior", () => { assert.ok(flags.includes("-ffp-contract=off")); });
  test("ProgPoW needs no generated DPC++ inputs while PearlHash retains its NVRTC headers", () => {
    const output = path.resolve("/build"), api = path.join(output, "nvrtc.h");
    assertRows([ false, true ], (nvrtc) =>
      assert.deepEqual(gpuGeneratedInputs("sycl/kawpow/kawpow.cpp", output, false, nvrtc, api), []));
    assert.deepEqual(gpuGeneratedInputs(pearlhashSource, output, false, true, api), [ api, path.join(output, "nvrtc-headers.inc") ]);
  });
  test("native field and tensor paths are not replaced with compatibility definitions", () => {
    assert.ok(flags.includes("-DMOM_NEXAPOW_SYCL_NATIVE_FIELD")); assert.ok(flags.includes("-DMOM_OCTOPUS_HAS_SYCL_NATIVE"));
    assert.doesNotMatch(flags.join(" "), /ADAPTIVECPP|PORTABLE_OPENCL|HAS_HIP/);
  });
  test("one forward-compatible target is derived, never a duplicated architecture list", () => {
    assert.equal(flags.filter((flag) => flag.startsWith("-fsycl-targets=")).length, 1);
    const architecture = "nvidia_gpu_sm_90";
    assert.deepEqual(dpcppGpuFlags(fixture(undefined, architecture), "dpcpp",
      `export MOM_COMBINED_TARGETS="\${MOM_COMBINED_TARGETS:-spir64,spir64_gen,${architecture}}"`),
    [ "-fsycl", "-DMOM_SYCL_HAS_CUDA", "-fsycl-targets=spir64,nvidia_gpu_sm_90" ]);
  });
  test("the combined graph retains portable Intel images for the maintained ZHash policy", () => {
    const target = flags.find(flag => flag.startsWith("-fsycl-targets="));
    assert.match(target || "", /^-fsycl-targets=spir64,nvidia_gpu_sm_\d+$/);
    assert.doesNotMatch(target || "", /spir64_gen|pvc|bmg|dg2/);
  });
  test("unrelated earlier gyp targets cannot supply the SYCL compiler flags", () => {
    const decoy = '"target_name":"cpu", "conditions":[["mom_sycl_impl==\'dpcpp-cuda\'",{"cflags+":["-DWRONG_TARGET"]}]],';
    assert.deepEqual(dpcppGpuFlags(fixture().replace('"targets":[{', '"targets":[{' + decoy + '"sources":[]},{')), dpcppGpuFlags(fixture()));
  });
  test("changed maintained optimization options propagate without a second flag registry", () => {
    assert.ok(dpcppGpuFlags(fixture([ "-fsycl -DMOM_SYCL_HAS_CUDA -O2 -fsycl-targets=<(mom_cuda_arch)" ])).includes("-O2"));
  });
  rejectCases(dpcppGpuFlags, /SYCL source graph/, [
    [ "missing or duplicate source targets fail closed", fixture().replace('"sycl"', '"unknown"'), gyp + gyp ],
  ]);
  rejectCases(dpcppGpuFlags, /compiler profile/, [
    [ "a missing architecture default cannot be guessed", fixture().replace("mom_cuda_arch%", "missing") ],
    [ "unknown or multiple target architectures are rejected",
      ...[ "auto", "sm_80", "nvidia_gpu_sm_80,nvidia_gpu_sm_90", "nvidia_gpu_sm_80;other" ].map(arch => fixture(undefined, arch)) ],
    [ "the selected NVIDIA condition must be present exactly once",
      fixture().replace("dpcpp-cuda", "other"), extraCondition(fixture(), "mom_sycl_impl=='dpcpp-cuda'") ],
    [ "a missing NVIDIA field cannot borrow another condition's valid flags",
      extraCondition(fixture().replace('"cflags+":', '"unrelated":'), "other") ],
  ]);
  testCases([
    [ "flag arrays are typed and cannot silently become empty options", /compiler (?:flags|profile)/, null, "-fsycl", [], [ 0 ], [ "" ]],
    [ "both SYCL compilation and CUDA feature admission are required", /Incomplete/, [ "-fsycl" ], [ "-DMOM_SYCL_HAS_CUDA" ]],
    [ "unresolved gyp or shell placeholders never reach the compiler", /unresolved/,
      ...[ "-I<(unknown)", "-I$(path)", "-I$SDK" ].map(extra => [ nvidiaFlags + " " + extra ]) ],
  ], (_t, pattern, ...inputs) => assertThrowsEach(dpcppGpuFlags, inputs.map(values => fixture(values)), pattern));
});

test.describe("Native combined GPU target policy", () => {
  const declaration = (targets) => `export MOM_COMBINED_TARGETS="\${MOM_COMBINED_TARGETS:-${targets}}"`;
  testValue("the maintained default retains Intel JIT and one NVIDIA target without host-specific AOT",
    assert.equal, () => combinedGpuTargets(read("scripts/combined-build.sh")), "spir64,nvidia_gpu_sm_80");
  for (const targets of [ "", "spir64", "nvidia_gpu_sm_80", "spir64,spir64", "spir64,nvidia_gpu_sm_80,nvidia_gpu_sm_90",
    "spir64,nvidia_gpu_sm_80,unknown", "spir64,nvidia_gpu_sm_80,$SDK", "spir64,nvidia_gpu_sm_80\n", "spir64,nvidia_gpu_sm_80\t" ]) {
    testThrows(`invalid target policy ${JSON.stringify(targets)} fails closed`,
      () => combinedGpuTargets(declaration(targets)), /combined GPU targets/);
  }
  test("missing and duplicated assignments cannot borrow another build policy", () => {
    const valid = declaration("spir64,nvidia_gpu_sm_80");
    assert.throws(() => combinedGpuTargets(""), /combined GPU targets/);
    assert.throws(() => combinedGpuTargets(valid + "\n" + valid), /combined GPU targets/);
  });
  testThrows("gyp and combined-worker architecture drift is rejected",
    () => dpcppGpuFlags(gyp, "dpcpp", declaration("spir64,nvidia_gpu_sm_90")), /architecture differs/);
  test("compilation and device linking carry the same target exactly once", () => {
    const compile = dpcppGpuFlags(gyp).filter(flag => flag.startsWith("-fsycl-targets="));
    const link = deviceLinkArgs(gyp, "/cuda", [ "/object.o" ], "/image.o").filter(flag => flag.startsWith("-fsycl-targets="));
    assert.deepEqual(link, compile); assert.equal(link.length, 1);
  });
  test("combined target policy participates in GPU content receipts", () => {
    assert.equal(nativeSourceInputs(repo, "gpu").graph["scripts/combined-build.sh"],
      fileHash(path.join(repo, "scripts/combined-build.sh")));
  });
});

test.describe("Native DPC++ source-specific policy", () => {
  test("reuses only the maintained ZHash source flag for the native mixed graph", () => {
    assert.deepEqual(dpcppSourceFlags(wrapper, "sycl/zhash/zhash.cpp"), [ "-DMOM_ZHASH_INTEL_LATE_BUCKETS" ]);
    assert.deepEqual(dpcppSourceFlags(wrapper, "sycl/c30/c30.cpp"), []);
  });
  test("oneAPI and portable OpenCL profiles do not acquire the mixed-graph source override", () => {
    assert.deepEqual(dpcppSourceFlags(wrapper, "sycl/zhash/zhash.cpp", "oneapi"), []);
    assert.deepEqual(dpcppSourceFlags(wrapper, "sycl/zhash/zhash.cpp", "dpcpp-opencl"), []);
  });
  testRejections("missing or malformed maintained source blocks fail closed",
    source => dpcppSourceFlags(source, "sycl/zhash/zhash.cpp"), () => [
      wrapper.replace(/\n {2}source_args=\(\)\n {2}if \[ -n "\$intel_aot_device" \][\s\S]*?\n {2}fi/, ""),
      wrapper.replace("-DMOM_ZHASH_INTEL_LATE_BUCKETS", "-DMOM_ZHASH_OTHER_LAYOUT"),
      wrapper + wrapper,
      wrapper + wrapper.replace("source_args=(-DMOM_ZHASH_INTEL_LATE_BUCKETS)", "source_args=()"),
    ], /source flag policy/);
});

test.describe("PearlHash V4 sm_120a image in the DPC++ CUDA profile", () => {
  test("only the DPC++ CUDA profile adds the V4 search, and only pearlhash.cpp dispatches to it", () => {
    assert.deepEqual(dpcppV4Sources("dpcpp"), [ pearlhashV4Source ]);
    for (const profile of [ "oneapi", "dpcpp-opencl", "acpp-cuda", "acpp-hip" ]) { assert.deepEqual(dpcppV4Sources(profile), []); }
    assert.deepEqual(dpcppSourceFlags(wrapper, pearlhashSource), [ "-DMOM_PEARLHASH_HAS_V4" ]);
    assert.deepEqual(dpcppSourceFlags(wrapper, pearlhashSource, "oneapi"), []);
    assert.deepEqual(dpcppSourceFlags(wrapper, pearlhashV4Source), []);
    // The release search is not in the shared gyp list, which feeds every profile; Engineering builds list it with
    // the same define in their combined worker.
    assert.ok(!syclSources(gyp).includes(pearlhashV4Source));
    const target = gyp.slice(gyp.search(/"target_name"\s*:\s*"sycl"/));
    const combined = target.slice(target.indexOf("mom_sycl_impl=='dpcpp-combined'"), target.indexOf("mom_sycl_impl=='dpcpp-opencl'"));
    assert.ok(combined.includes(`"${pearlhashV4Source}"`) && combined.includes("-DMOM_PEARLHASH_HAS_V4"));
  });
  test("the V4 compile and device link target sm_120a alone without the sm_80 PTX ISA pin", () => {
    const objects = [ path.resolve("/build/22.o") ], output = path.resolve("/build/device-linked-v4.o");
    for (const args of [ dpcppGpuFlags(gyp).concat([ "--cuda-path=/cuda", ...dpcppCudaPtxFlags ]), deviceLinkArgs(gyp, path.resolve("/cuda"), objects, output) ]) {
      const v4 = dpcppSm120aArgs(args);
      assert.deepEqual(v4.filter(flag => /sycl-targets|sycl-target-backend|cuda-gpu-arch/.test(flag)),
        [ "-fsycl-targets=nvptx64-nvidia-cuda", "-Xsycl-target-backend=nvptx64-nvidia-cuda", "--cuda-gpu-arch=sm_120a" ]);
      assert.ok(!v4.some(flag => dpcppCudaPtxFlags.includes(flag)));
      assert.ok(v4.some(flag => flag.startsWith("--cuda-path=")));
      assert.equal(v4.length, args.length + 2 - dpcppCudaPtxFlags.length);
    }
    const plan = dpcppCompileCommands({ sources: [ pearlhashSource, pearlhashV4Source ], repo: "/checkout", output: "/build", sdk: "/sdk",
      compiler: "/sdk/bin/clang++", flags: [ ...dpcppGpuFlags(gyp), "--cuda-path=/cuda", ...dpcppCudaPtxFlags ], wrapper, profile: "dpcpp" });
    assert.ok(plan[0]?.args.includes("-DMOM_PEARLHASH_HAS_V4") && plan[0]?.args.includes(dpcppCudaPtxFlags[0] || ""));
    assert.ok(plan[1]?.args.includes("--cuda-gpu-arch=sm_120a") && !plan[1]?.args.includes(dpcppCudaPtxFlags[0] || ""));
  });
  test("a changed argument shape fails instead of building the V4 search for another target", () => {
    const args = dpcppGpuFlags(gyp).concat(dpcppCudaPtxFlags);
    assert.throws(() => dpcppSm120aArgs(args.filter(flag => !flag.startsWith("-fsycl-targets="))), /sm_120a/);
    assert.throws(() => dpcppSm120aArgs(args.filter(flag => !dpcppCudaPtxFlags.includes(flag))), /sm_120a/);
    assert.throws(() => dpcppSm120aArgs([ ...args, "-fsycl-targets=spir64" ]), /sm_120a/);
  });
});

test.describe("Deterministic DPC++ SYCL translation-unit identities", () => {
  const files = [ "sycl/kawpow/kawpow.cpp", "sycl/c29/c29.cpp", "sycl/c30/c30.cpp" ];
  for (const profile of profiles) {
    test(`${profile} IDs are stable, unique per TU and independent of checkout/output roots`, () => {
      const prefixes = files.map(file => dpcppUniquePrefixFlags(file, profile));
      const values = prefixes.map(flags => flags[1] || "");
      assert.equal(new Set(values).size, files.length);
      assert.ok(values.every(value => /^-fsycl-unique-prefix=uid[0-9a-f]{16}$/.test(value)));
      for (const [ index, file ] of files.entries()) {
        const expected = "uid" + sha256("mom-sycl-unique-prefix-v1\n" + profile + "\n" + file + "\n").slice(0, 16);
        assert.equal(values[index], "-fsycl-unique-prefix=" + expected);
      }
      assert.deepEqual(dpcppUniquePrefixFlags(files[0] || "", profile), prefixes[0]);
      assert.notDeepEqual(dpcppUniquePrefixFlags(files[0] || "", profile === "oneapi" ? "dpcpp" : "oneapi"), prefixes[0]);
      assert.deepEqual(dpcppUniquePrefixFlags("sycl/blake2/blake2b.c", profile), []);
      assert.deepEqual(dpcppUniquePrefixFlags("/checkout/sycl/c29/c29.cpp", profile), []);
      assert.deepEqual(dpcppUniquePrefixFlags(files[0] || "", "acpp-cuda"), []);
      assert.deepEqual(dpcppUniquePrefixFlags(files[0] || "", "acpp-hip"), []);

      const plan = (repo, output) => dpcppCompileCommands({ sources: [ files[0] || "", "sycl/blake2/blake2b.c" ], repo, output,
        sdk: "/sdk", compiler: "/sdk/bin/clang++", flags: [ "-fsycl" ], wrapper, profile });
      const first = plan("/checkout/first", "/build/first"), moved = plan("/checkout/moved", "/build/nested/moved");
      assert.deepEqual(first[0]?.sourceFlags, moved[0]?.sourceFlags);
      const prefixOption = "-Xclang", prefixArgs = [ prefixOption, values[0] || "" ];
      const command = first[0]?.args || [], prefixIndex = command.indexOf(prefixOption);
      assert.ok(command.includes("-fsycl"));
      assert.deepEqual(command.slice(prefixIndex, prefixIndex + prefixArgs.length), prefixArgs,
        "the compile driver receives one adjacent cc1-forwarding pair for host and device");
      assert.equal(prefixIndex + prefixArgs.length, command.indexOf("-MD"), "the explicit prefix is the last compile flag and wins the cc1 ordering");
      assert.ok(!(first[1]?.args || []).some(flag => flag.startsWith("-fsycl-unique-prefix=")), "plain C remains unchanged");
    });
  }
  testValue("retains the exact oneAPI namespace/hash used by the Windows Intel path",
    assert.deepEqual, () => dpcppUniquePrefixFlags("sycl/kawpow/kawpow.cpp", "oneapi"),
    [ "-Xclang", "-fsycl-unique-prefix=uide1aae4a6a5850362" ]);
});

test.describe("Static DPC++ image registration lifetime", { skip: process.platform !== "linux" }, () => {
  const run = (command, args) => expectRun(command, args, { timeout: 30000 }).stdout;
  function remap(object, output, profile) {
    const sections = run("readelf", [ "--sections", "--wide", object ]);
    run("objcopy", [ ...deviceRegistrationArgs(sections, profile), object, output ]);
  }
  const sections = "  [10] .init_array.1 INIT_ARRAY 00000000\n  [12] .fini_array.1 FINI_ARRAY 00000000\n";
  test("only the pinned wrapper's registration section names are retimed", () => {
    assert.deepEqual(deviceRegistrationArgs(sections).slice(0, 4), [ "--rename-section", ".init_array.1=.init_array", "--rename-section", ".fini_array.1=.fini_array" ]);
  });
  for (const profile of profiles) {
    test(`${profile} binds static registration to its own deferred image gates`, () => {
      const key = profile.replaceAll("-", "_");
      assert.deepEqual(deviceRegistrationArgs(sections, profile).slice(4), [ "--redefine-sym", "__sycl_register_lib=mom_native_register_" + key,
        "--redefine-sym", "__sycl_unregister_lib=mom_native_unregister_" + key ]);
    });
  }
  testRejections("unknown profile names cannot select or inject an image callback",
    profile => deviceRegistrationArgs(sections, profile),
    [ "", "acpp-hip", "oneapi;other", "oneapi\nother" ], /registration profile/);
  test("only the two original C imports admit the pinned merged image wrapper", () => {
    const symbols = "__sycl_register_lib U\n__sycl_unregister_lib U\nmemcpy U\n";
    assert.doesNotThrow(() => deviceRegistrationImports(symbols));
    assertThrowsEach(deviceRegistrationImports, [ "", symbols + "__sycl_register_lib U\n", symbols.replace("__sycl_register_lib U", "__sycl_register_lib T 0"),
      symbols.replace("__sycl_unregister_lib", "__sycl_unregister_lib_other") ], /registration imports/);
  });
  test("each remapped graph must import exactly its own two deferred callbacks", () => {
    for (const profile of profiles) {
      const key = profile.replaceAll("-", "_");
      const symbols = `mom_native_register_${key} U\nmom_native_unregister_${key} U\n`;
      assert.doesNotThrow(() => deviceRegistrationImports(symbols, profile));
      assertThrowsEach(value => deviceRegistrationImports(value, profile), [ "", symbols + symbols, symbols.replace("unregister", "register"),
        "__sycl_register_lib U\n__sycl_unregister_lib U\n" ], /registration imports/);
    }
    assert.throws(() => deviceRegistrationImports("", "acpp-hip"), /registration profile/);
  });
  directoryTest("real object remapping binds each profile's callbacks and leaves unrelated imports intact", "mom-static-remap-", (directory) => {
    const source = path.join(directory, "image.cpp"), object = path.join(directory, "image.o");
    fs.writeFileSync(source, 'extern "C" void __sycl_register_lib(void*);\nextern "C" void __sycl_unregister_lib(void*);\n' +
      'extern "C" void other_callback(void*);\n' +
      'extern "C" void callbacks(void* p){__sycl_register_lib(p);__sycl_unregister_lib(p);other_callback(p);}\n' +
      '__attribute__((section(".init_array.1"),used)) static void(*init)(void*)=__sycl_register_lib;\n' +
      '__attribute__((section(".fini_array.1"),used)) static void(*fini)(void*)=__sycl_unregister_lib;\n');
    run(process.env["CXX"] || "c++", [ "-O2", "-fPIC", "-c", source, "-o", object ]);
    deviceRegistrationImports(run("nm", [ "-P", "-u", object ]));
    for (const profile of profiles) {
      const output = path.join(directory, profile + ".o");
      remap(object, output, profile);
      const symbols = run("nm", [ "-P", "-u", output ]);
      deviceRegistrationImports(symbols, profile);
      assert.doesNotMatch(symbols, /^__sycl_(?:un)?register_lib\s/m);
      assert.match(symbols, /^other_callback U(?:\s|$)/m);
    }
  });
  for (const name of [ "init", "fini" ]) {
    const lines = sections.split("\n"), matches = line => line.includes("." + name + "_array");
    rejectCases(deviceRegistrationArgs, /registration lifetime/, [
      [ `missing ${name} lifetime metadata fails closed`, lines.filter(line => !matches(line)).join("\n") ],
      [ `duplicated ${name} lifetime metadata is not silently merged`, sections + lines.find(matches) ],
    ]);
  }
  rejectCases(deviceRegistrationArgs, /registration lifetime/, [
    [ "a different compiler priority needs requalification", sections.replaceAll("_array.1 ", "_array.2 ") ],
    [ "arbitrary sections cannot pretend to be constructor/destructor arrays", sections.replaceAll("INIT_ARRAY", "PROGBITS") ],
  ]);
  testValue("retiming does not remove sections, edit code or disable relocation protection",
    assert.doesNotMatch, () => deviceRegistrationArgs(sections).join(" "), /remove|strip|update|-no-pie|set-section/);
  testRows("full Level Zero context constructors survive archive search without forcing unrelated SDKs", [ "libraries", "links" ], (key) => {
    const args = nativeGpuLinkArgs({ flags: [], libraries: [], links: [], objects: [], [key]: [ "/sdk/libze_loader.a", "/sdk/libur_loader.a" ]});
    assert.deepEqual(args, [ "-Wl,--start-group", "-Wl,--push-state,--whole-archive", "/sdk/libze_loader.a",
      "-Wl,--pop-state", "/sdk/libur_loader.a", "-Wl,--end-group" ]);
  });
  directoryTest("real static startup/shutdown fails before, and passes after, lifetime normalization", "mom-static-registration-", (directory) => {
    fs.writeFileSync(path.join(directory, "runtime.cpp"), "#include <cstdlib>\nint* state=new int(7);\n" +
      'extern "C" void register_image(){if(!state)std::_Exit(86);++*state;}\n' +
      'extern "C" void unregister_image(){if(!state)std::_Exit(87);--*state;}\n' +
      "__attribute__((destructor(110))) static void shutdown(){if(!state||*state!=7)std::_Exit(88);delete state;state=nullptr;}\n" +
      "int main(){return state&&*state==8?0:89;}\n");
    fs.writeFileSync(path.join(directory, "image.cpp"), 'extern "C" void register_image();extern "C" void unregister_image();\n' +
      '__attribute__((section(".init_array.1"),used)) static void(*image_init)()=register_image;\n' +
      '__attribute__((section(".fini_array.1"),used)) static void(*image_fini)()=unregister_image;\n');
    const cxx = process.env["CXX"] || "c++", runtime = path.join(directory, "runtime.o"), image = path.join(directory, "image.o");
    for (const [ source, object ] of [[ "runtime.cpp", runtime ], [ "image.cpp", image ]]) {
      run(cxx, [ "-std=c++17", "-O2", "-fPIC", "-c", path.join(directory, source || ""), "-o", object || "" ]);
    }
    const fixed = path.join(directory, "fixed.o"), archive = path.join(directory, "runtime.a");
    function linkAndRun(name, objects, status = 0) {
      const executable = path.join(directory, name);
      run(cxx, [ "-pie", ...objects, "-o", executable ]);
      expectRun(executable, [], { status, timeout: status ? 5000 : 30000 });
    }
    linkAndRun("before", [ runtime, image ], 86);
    remap(image, fixed);
    linkAndRun("after", [ runtime, fixed ]);
    // Even normalized images fail if a static runtime's constructors follow registration.
    // Exercise the shared application's real link recipe, not just a source-text assertion.
    run("ar", [ "crs", archive, runtime ]);
    const links = [ "-Wl,--whole-archive", archive, "-Wl,--no-whole-archive" ];
    linkAndRun("reversed", [ fixed, ...links ], 86);
    linkAndRun("linked", nativeGpuLinkArgs({ flags: [], libraries: [], links, objects: [{ object: fixed }]}));
  });
  test("the maintained builder normalizes registration before isolating the whole graph", () => {
    assertMatches(builder, [ /deviceRegistrationArgs\(sections\.stdout, profile\)/, /\.\.\.hostObjects, registeredDevice/ ]);
    assert.doesNotMatch(builder, /extraHostObjects|cudaImageCompileCommand|imageCommand/);
  });
});

test.describe("Native DPC++ selected CUDA device tools", { skip: process.platform !== "linux" }, () => {
  test("device linking finds hashed selected-SDK ptxas before an ambient tool", t => {
    const root = plainTempDir(t, "mom-cuda-device-tools-"), cuda = path.join(root, "cuda"),
      selectedBin = path.join(cuda, "bin"), ambient = path.join(root, "ambient");
    for (const name of [ "ptxas", "fatbinary" ]) { writeFile(path.join(selectedBin, name), "#!/bin/sh\nexit 0\n", 0o755); }
    writeFile(path.join(ambient, "ptxas"), "#!/bin/sh\nexit 77\n", 0o755);
    const setup = cudaDeviceLinkSetup(cuda, { PATH: ambient });
    const ptxas = path.join(selectedBin, "ptxas");
    assert.deepEqual(setup.files, [ ptxas, path.join(selectedBin, "fatbinary") ]);
    assert.equal(setup.inputs[ptxas], fileHash(ptxas));
    assert.equal(buildFileInputs(setup.files)[ptxas], setup.inputs[ptxas]);
    assert.equal(setup.environment["PATH"]?.split(path.delimiter)[0], selectedBin);
    const resolved = expectRun("/bin/sh", [ "-c", "command -v ptxas" ], { env: setup.environment });
    assert.equal(resolved.stdout.trim(), ptxas);
    fs.unlinkSync(ptxas);
    assert.throws(() => cudaDeviceLinkSetup(cuda, { PATH: ambient }), /executable ptxas/);
    assertMatches(builder, [ /\.\.\.\(cudaLink\?\.files \|\| \[\]\)/, /"device-link", 900000,\s*cudaLink\?\.environment/ ]);
  });
});

test.describe("Native DPC++ source build boundary", () => {
  const args = [ "sdk", "cuda", "output" ].map((name) => path.resolve("/build", name));
  const env = { MOM_AOT_NVRTC_SDK: path.resolve("/build/nvrtc"), MOM_AOT_NVRTC_HEADERS: path.resolve("/build/headers.inc") };
  test("all SDKs, immutable headers and output are explicit absolute inputs", () => {
    assert.deepEqual(buildInputs(env, args), { sdk: args[0], cuda: args[1], output: args[2], nvrtc: env.MOM_AOT_NVRTC_SDK, headers: env.MOM_AOT_NVRTC_HEADERS });
  });
  for (const field of [ "MOM_AOT_NVRTC_SDK", "MOM_AOT_NVRTC_HEADERS" ]) {
    test(`missing ${field} cannot silently use a system installation`, () => { assert.throws(() => buildInputs({ ...env, [field]: undefined }, args), /absolute/); });
  }
  rejectCases(values => buildInputs(env, values), /absolute/, [
    [ "every positional input rejects a relative path", ...args.map((_, i) => args.with(i, "relative")) ],
    [ "missing and surplus arguments are rejected before output creation", args.slice(1), [ ...args, path.resolve("/extra") ]],
  ]);
  testRejections("compiler/header inputs cannot contain control characters",
    value => buildInputs({ ...env, MOM_AOT_NVRTC_HEADERS: value }, args),
    () => [ path.resolve("/build/bad") + "\n", path.resolve("/build/bad") + "\0" ], /absolute/);
  test("build-only admission precedes all SDK, compiler and output access", () => checkBuildGate("build-native-gpu.js"));
  sourceTests(builder, [
    [ "the complete original kernel graph keeps uniform static compiler layout", [
      /engineeringFlags = dpcppGpuFlags\(gyp, profile\)/, /"-DMOM_STATIC_NVRTC", "-DMOM_EMBEDDED_NVRTC_HEADERS"/,
      /"-DMOM_EMBEDDED_SYCL"/, /"-MD", "-MF"/,
    ], /MOM_EMBEDDED_SYCL_JIT|kawpow-jit-resources\.inc/ ],
    // Each source's result and log must be written before the failed ones are reported together.
    [ "ordinary compile failures retain all algorithm results; uncertain lifecycle stops", [
      /\n {2}}\n {2}const failure = objectFailure\("DPC\+\+ source build failed", rows\);/,
      /result\.error \|\| result\.signal \|\| result\.status === null/,
    ], /nvidia-smi|\/dev\/nvidia|spawnSync\(.*controller-native/ ],
  ]);
  testRows("build tools never become normal Engineering or release commands implicitly",
    [ "scripts/dev.js", "scripts/build-release.js" ],
    (file) => assert.doesNotMatch(read(file), /build-native-gpu/));
});

test.describe("Native oneAPI mixed frontend admission", () => {
  const upstream = path.resolve("/build/dpcpp/bin/clang++"), vendor = path.resolve("/vendor/oneapi/bin/icpx");
  const mixedSources = [ "beamhash3", "c29", "c30", "etchash", "fishhash", "hoohash", "kawpow", "nexapow",
    "octopus", "pearlhash", "walahash", "xelishashv3", "zelhash" ].map(algo => `sycl/${algo}/${algo}.cpp`);
  mixedSources.push("sycl/nexapow/validation.cpp");
  test("selects the vendor frontend for exactly the qualified TUs including A770 correctness fixes", () => {
    const allSources = [ ...sources, "sycl/hoohash/host-math.c" ];
    const selected = allSources.filter(file => sourceCompiler(upstream, file, "oneapi", vendor) !== upstream).sort();
    assert.deepEqual(selected, [ ...mixedSources ].sort());
    for (const file of allSources) { assert.equal(sourceCompiler(upstream, file, "oneapi", undefined), upstream); }
  });
  test("the mixed frontend does not change selected source objects or device-link inputs", () => {
    const objects = sources.map((_, index) => path.resolve(`/build/out/${index}.o`)), output = path.resolve("/build/out/device.o");
    const link = deviceLinkArgs(gyp, undefined, objects, output, "oneapi");
    assert.deepEqual(link.slice(-objects.length - 2), [ ...objects, "-o", output ]);
    assert.ok(!link.includes(vendor));
    assert.match(builder, /run\(compiler, \[\s*\.\.\.systemFlags, \.\.\.deviceLinkArgs\(/);
  });
  testRows("other compiler profiles remain upstream and reject the oneAPI override", [ "dpcpp", "dpcpp-opencl" ], (profile) => {
    for (const file of mixedSources) { assert.equal(sourceCompiler(upstream, file, profile, vendor), upstream); }
    const env = { MOM_AOT_DPCPP_PROFILE: profile, MOM_AOT_ONEAPI_CXX: vendor };
    assert.throws(() => oneapiCompilerPath(env, profile), /only valid for the oneapi profile/);
    assert.throws(() => buildInputs(env, [ path.resolve("/build/sdk"), path.resolve("/build/out") ]), /only valid for the oneapi profile/);
  });
  test("invalid vendor admission fails before tool launch or output creation", { skip: process.platform !== "linux" }, t => {
    const root = plainTempDir(t, "mom-oneapi-admission-"), output = path.join(root, "output");
    checkBuildGate("build-native-gpu.js", [ path.join(root, "sdk"), output ], {
      MOM_AOT_BUILD_ONLY: "1", MOM_AOT_DPCPP_PROFILE: "oneapi", MOM_AOT_ONEAPI_CXX: path.join(root, "missing", "icpx"),
    }, /oneAPI compiler must be a regular executable/, /Cannot query selected DPC\+\+ compiler/);
    assert.equal(fs.existsSync(output), false);
  });
  test("the admitted Intel frontend version and executable participate in provenance hashes", { skip: process.platform !== "linux" }, t => {
    const root = plainTempDir(t, "mom-oneapi-receipt-"), compiler = path.join(root, "icpx");
    fs.writeFileSync(compiler, "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then printf 'Intel vendor icpx test 2026.0\\n'; else exit 7; fi\n", { mode: 0o755 });
    const env = { MOM_AOT_DPCPP_PROFILE: "oneapi", MOM_AOT_ONEAPI_CXX: compiler };
    assert.equal(oneapiCompilerPath(env, "oneapi"), compiler);
    const admitted = admitOneapiCompiler(env, "oneapi");
    assert.ok(admitted); assertProperties(admitted, { compiler, versionSha256: sha256(admitted.version) });
    const sdkBefore = buildFileInputs([ compiler ]); assert.equal(sdkBefore[compiler], fileHash(compiler));
    fs.appendFileSync(compiler, "# changed input\n"); assert.notEqual(fileHash(compiler), sdkBefore[compiler]);
  });
  test("a changed reported compiler version fails final verification", { skip: process.platform !== "linux" }, t => {
    const root = plainTempDir(t, "mom-oneapi-version-"), compiler = path.join(root, "icpx"), version = path.join(root, "version");
    fs.writeFileSync(version, "Intel oneAPI DPC++/C++ Compiler 2026.2.0\\n");
    fs.writeFileSync(compiler, `#!/bin/sh\nif [ "$1" = "--version" ]; then cat '${version}'; else exit 7; fi\n`, { mode: 0o755 });
    const admitted = admitOneapiCompiler({ MOM_AOT_ONEAPI_CXX: compiler }, "oneapi");
    assert.doesNotThrow(() => verifyOneapiCompiler(admitted));
    fs.writeFileSync(version, "Intel oneAPI DPC++/C++ Compiler 2026.3.0\\n");
    assert.throws(() => verifyOneapiCompiler(admitted), /version changed during compilation/);
  });
  testRejections("path admission rejects relative and control-character paths",
    value => oneapiCompilerPath({ MOM_AOT_DPCPP_PROFILE: "oneapi", MOM_AOT_ONEAPI_CXX: value }, "oneapi"),
    () => [ "relative", path.resolve("/build/bad") + "\n", path.resolve("/build/bad") + "\0" ], /absolute executable/);
  test("non-Intel output, non-executable and directory paths fail closed", { skip: process.platform !== "linux" }, t => {
    const root = plainTempDir(t, "mom-oneapi-invalid-");
    assertThrowsEach(file => admitOneapiCompiler({ MOM_AOT_ONEAPI_CXX: file }, "oneapi"), [
      [ writeFile(path.join(root, "icpx"), "not executable\n", 0o644), /regular executable/ ],
      [ mkdir(path.join(root, "directory")), /regular executable/ ],
      [ writeFile(path.join(root, "not-intel"), "#!/bin/sh\nprintf 'clang version 99\\n'\n", 0o755), /did not identify as Intel/ ],
    ]);
  });
});

test.describe("Native Intel maintained fast-path graph", () => {
  const intel = dpcppGpuFlags(gyp, "oneapi");
  const env = { MOM_AOT_DPCPP_PROFILE: "oneapi" };
  const args = [ path.resolve("/build/sdk"), path.resolve("/build/intel") ];
  for (const flag of [ "-DMOM_SYCL_INTEL_LAYOUT", "-DPEARLHASH_ESIMD", "-DWALAHASH_ESIMD", "-DOCTOPUS_ESIMD", "-DMOM_C29_INTEL",
    "-DMOM_BEAMHASH3_INTEL_PAIR32", "-DMOM_ZHASH_INTEL_LATE_BUCKETS" ]) {
    test(`Intel retains the maintained ${flag} fast path`, () => { assert.ok(intel.includes(flag)); });
  }
  test("Intel never inherits NVIDIA/HIP or generic compatibility image definitions", () => {
    assert.ok(intel.includes("-fsycl"));
    assert.doesNotMatch(intel.join(" "), /HAS_CUDA|HAS_HIP|PORTABLE_OPENCL|nvidia_gpu/);
  });
  test("Intel preserves size_t IDs for Pearl matrices larger than INT_MAX", () => {
    assert.ok(intel.includes("-fno-sycl-id-queries-fit-in-int"));
    assert.equal(32768 * 65536, 2 ** 31); // An admitted custom Pearl shape, not a launch reduced to fit int.
  });
  test("Windows Intel Engineering builds retain the same full-width ID contract", () => {
    assertMatches(gyp, [ /"\/fsycl",\s*"\/clang:-fno-sycl-id-queries-fit-in-int"/, /"\/DMOM_SYCL_INTEL_LAYOUT"/ ]);
  });
  test("device linking retains explicit large-range metadata from the Intel compilation policy", () => {
    const range = "-fno-sycl-id-queries-fit-in-int";
    // Supply the option independently, so a missing compile flag cannot hide a second link-filter defect.
    const explicit = gyp.replaceAll(range, "").replace("-DPEARLHASH_ESIMD", range + " -DPEARLHASH_ESIMD");
    const linked = deviceLinkArgs(explicit, undefined, singleObject, deviceImage, "oneapi");
    assert.equal(linked.filter(flag => flag === range).length, 1);
  });
  testRows("Intel's range and arena policy does not change CUDA or portable OpenCL compilation", [ "dpcpp", "dpcpp-opencl" ], (profile) => {
    assert.ok(!dpcppGpuFlags(gyp, profile).includes("-fno-sycl-id-queries-fit-in-int"));
    assert.ok(!dpcppGpuFlags(gyp, profile).includes("-DMOM_SYCL_INTEL_LAYOUT"));
  });
  test("Intel's flags do not depend on an unrelated NVIDIA architecture default", () => {
    assert.deepEqual(dpcppGpuFlags(gyp.replace('"mom_cuda_arch%"', '"unrelated"'), "oneapi"), intel);
  });
  const condition = "mom_sycl_impl=='dpcpp'";
  rejectCases(graph => dpcppGpuFlags(graph, "oneapi"), /compiler profile/, [
    [ "Intel cannot fall back to a combined or NVIDIA profile when its own condition disappears",
      gyp.replace('"' + condition + '", {', '"unknown", {') ],
    [ "ambiguous Intel profiles fail closed instead of picking the first", extraCondition(gyp, condition, [ "-fsycl" ]) ],
    [ "a missing Intel field cannot borrow a later condition's valid flags", JSON.stringify({ targets: [{ target_name: "sycl", sources, conditions: [
      [ condition, { unrelated: [ "-fsycl" ]}], [ "other", { "cflags+": [ "-fsycl" ]}],
    ]}]}) ],
  ]);
  testRows("unknown compiler keys cannot select arbitrary gyp conditions", [ "opencl", "dpcpp-combined", "../oneapi", "oneapi'" ], (key) => {
    assert.throws(() => dpcppGpuFlags(gyp, key), /compiler profile/);
    assert.throws(() => buildInputs({ ...env, MOM_AOT_DPCPP_PROFILE: key }, args), /explicit/);
  });
  test("Intel needs only its pinned SDK and a new output root, never a CUDA toolkit", () => {
    assert.deepEqual(buildInputs(env, args), { sdk: args[0], output: args[1], cuda: undefined, nvrtc: undefined, headers: undefined });
    assert.deepEqual(buildInputs({ ...env, MOM_AOT_NVRTC_SDK: "unrelated", MOM_AOT_NVRTC_HEADERS: "unrelated" }, args), buildInputs(env, args));
  });
  test("both Intel positional paths remain explicit, absolute and free of controls", () => {
    assertRows(args.entries(), ([ index, arg ]) =>
      assertThrowsEach(value => buildInputs(env, args.with(index, value)), [ "relative", arg + "\n" ], /absolute/));
    assert.throws(() => buildInputs(env, [ ...args, path.resolve("/extra") ]), /absolute/);
  });
  test("Intel's device link keeps SPIR-V, PIC, per-kernel split and no application SYCL library", () => {
    const linked = deviceLinkArgs(gyp, undefined, singleObject, deviceImage, "oneapi");
    checkLinkFlags(linked, [ "-fsycl-targets=spir64", "-fPIC", split, "-nolibsycl" ], /cuda|nvidia|embed-ir|(?:^| )-D/);
    assert.throws(() => deviceLinkArgs(gyp, path.resolve("/unrelated/cuda"), singleObject, path.resolve("/out.o"), "oneapi"), /unique absolute/);
  });
});

test.describe("Native DPC++ device-image link policy", () => {
  const link = "mom_sycl_impl=='dpcpp' or mom_sycl_impl=='dpcpp-combined'";
  function profile(values = [ split ], earlier = []) {
    return JSON.stringify({ targets: [{ target_name: "mom", conditions: [ ...earlier, [ link, { "ldflags+": values }]]}]});
  }
  testValue("the real release worker's final device split is retained",
    assert.deepEqual, () => dpcppDeviceLinkFlags(gyp), [ split ]);
  rejectCases(dpcppDeviceLinkFlags, /device-link profile/, [
    [ "compile flags alone cannot silently become a complete device-link recipe", fixture() ],
    [ "the maintained link condition is required", "" ],
    [ "duplicate link profiles are ambiguous, not a fallback choice", profile(undefined, [[ link, { "ldflags+": [ split ]}]]) ],
    [ "unknown device grouping requires explicit requalification",
      ...[ "auto", "per_source", "off" ].map(mode => profile([ "-fsycl-device-code-split=" + mode ])) ],
    [ "an absent split cannot merge all algorithms into one code-generation unit", profile([]) ],
    [ "link options must remain a typed array", ...[ null, 1, split, [ false ]].map(values => profile(values)) ],
    [ "extra options never implicitly change kernel optimization or dependencies", profile([ split, "-ffast-math" ]) ],
  ]);
  test("unrelated earlier link conditions cannot override the selected worker", () => {
    assert.deepEqual(dpcppDeviceLinkFlags(profile(undefined, [[ "other", { "ldflags+": [ "-DWRONG" ]}]])), dpcppDeviceLinkFlags(profile()));
  });
  test("compile-only IR embedding never reaches the device wrapper", () => {
    const args = deviceLinkArgs(gyp, path.resolve("/cuda"), singleObject, deviceImage);
    // The generated wrapper must link into a hardened PIE too.
    checkLinkFlags(args, [ "-nolibsycl", "-fsycl-link", "-fPIC", split, "-ffp-contract=off", "-O3" ], /embed-ir|(?:^| )-D/);
  });
  test("every DPC++ CUDA compile and device link keeps the embedded PTX ISA flag", () => {
    assert.deepEqual([ ...dpcppCudaPtxFlags ], [ "--cuda-feature=+ptx85" ]);
    const cudaLink = deviceLinkArgs(gyp, path.resolve("/cuda"), singleObject, deviceImage), spirLink = deviceLinkArgs(gyp, undefined, singleObject, deviceImage, "oneapi");
    for (const flag of dpcppCudaPtxFlags) { assert.ok(cudaLink.includes(flag), flag); assert.ok(!spirLink.includes(flag), flag); }
    const count = (text, pattern) => text.match(pattern)?.length || 0;
    // Linux release compile and device link: every --cuda-path carries the flags.
    assert.equal(count(builder, /`--cuda-path=\$\{cuda\}`, \.\.\.dpcppCudaPtxFlags/g), 2);
    assert.equal(count(builder, /`--cuda-path=\$\{cuda\}`/g), 2);
    // Linux dev wrapper: the same flags on its compile and link for nvidia targets.
    assert.ok(wrapper.includes(`*,nvidia_gpu_*) cuda_ptx_args=(${dpcppCudaPtxFlags.join(" ")}) ;;`));
    assert.equal(count(wrapper, /"\$\{cuda_ptx_args\[@\]\}"/g), 2);
    // Windows dev build: reads the flags from native-gpu-build.js and passes them to the nvptx compile and the link.
    const windows = read("scripts/build-sycl-cuda-win.ps1");
    assert.equal(count(windows, /-fsycl-targets=\$targets"\) \+ \$cudaPtxArgs \+/g), 2);
    assert.equal(count(windows, /-fsycl-targets=\$targets"/g), 2);
    const reader = windows.match(/\$cudaPtxArgs = @\(& node -e '([^']+)'/)?.[1];
    assert.ok(reader);
    const result = expectRun(process.execPath, [ "-e", reader, path.join(repo, "scripts/native-gpu-build.js") ], { timeout: 10000 });
    assert.deepEqual(result.stdout.split("\n").filter(Boolean), [ ...dpcppCudaPtxFlags ]);
  });
  test("device objects cannot be duplicated or reinterpreted as relative compiler options", () => {
    const object = path.resolve("/build/1.o");
    assert.throws(() => deviceLinkArgs(gyp, path.resolve("/cuda"), [ object, object ], path.resolve("/out.o")), /unique absolute/);
    assert.throws(() => deviceLinkArgs(gyp, path.resolve("/cuda"), [ "-plugin=evil" ], path.resolve("/out.o")), /unique absolute/);
  });
  test("importing the build tool cannot query any device or SDK", () => {
    expectRun(process.execPath, [ "-e", `require(${JSON.stringify(builderPath)})` ], {
      stdout: "", stderr: "", timeout: 5000, env: { ...process.env, MOM_AOT_BUILD_ONLY: "0", PATH: "/unavailable" },
    });
  });
  test("per-source progress evidence reuses the frozen SDK hashes instead of rehashing every input", () => {
    const expression = builder.match(/sdkFiles: (Object\.fromEntries\(explicitSdkFiles\.map\([^\n]+\)\)),\n/);
    assert.ok(expression?.[1]);
    const sdkBefore = { [path.resolve("/sdk/header.h")]: "a".repeat(64), [path.resolve("/sdk/ptxas")]: "b".repeat(64) };
    const evidence = runInNewContext(expression[1], { sdkBefore, explicitSdkFiles: Object.keys(sdkBefore),
      hash: () => { throw new Error("redundant SDK read"); } });
    assert.deepEqual(Object.entries(evidence), Object.entries(sdkBefore));
    assert.match(builder, /completeBuildInputs\([^\n]+startedAt, sdkBefore\)/, "final post-link revalidation must remain");
  });
});

const graphNames = [ ...new Set([ sourceInputs(repo), nativeSourceInputs(repo, "cpu"), nativeSourceInputs(repo, "gpu"), nativeApplicationBuildInputs(repo) ]
  .flatMap(state => Object.keys(state.graph))) ];

/** Miniature source trees, not compiler execution or edits to the real repository.
 * @param {import("node:test").TestContext} t */
function fixture_1(t) {
  const root = tempDir(t, "mom-native-inputs-");
  const put = (name, value) => writeFile(path.join(root, name), value);
  for (const name of [ ...graphNames, "native/core.cpp", "native/core.h", "sycl/kernel.cpp", "sycl/kernel.inc", "xmrig/hash.h", "runtime/host.cpp", "mom.js" ]) { put(name, "fixture:" + name); }
  return { root, put };
}
const sourceTest = fixtureTests({}, fixture_1);

// Take a fresh receipt for each edit. Unaffected graphs must still equal their original
// snapshot after *every* edit, including when several helpers change in the same tree.
function editSources(name, files, { stale = [], stable = [], before, after = "changed", backdate, error = /stale/ }) {
  sourceTest(name, ({ root, put }) => {
    const read = {
      engineering: () => sourceInputs(root),
      cpu: () => nativeSourceInputs(root, "cpu"),
      gpu: () => nativeSourceInputs(root, "gpu"),
      application: () => nativeApplicationBuildInputs(root),
    };
    const snapshot = keys => Object.fromEntries(keys.map(key => [ key, read[key]() ]));
    const original = snapshot(stable);
    for (const file of files) {
      if (before !== undefined) { put(file, before); }
      const current = snapshot(stale);
      if (after === null) { fs.unlinkSync(path.join(root, file)); } else {
        const changed = put(file, after);
        if (backdate) { fs.utimesSync(changed, 1, 1); }
      }
      for (const key of stale) {
        const label = key + " after editing " + file;
        const actual = read[key]();
        assert.throws(() => verifySourceInputs(current[key], actual, label), error, label);
      }
      for (const key of stable) { assert.deepEqual(read[key](), original[key], key + " after editing " + file); }
    }
  });
}

/** Shared miniature application admission fixture; no real SDK, compiler or device. */
function application(t, factory = "mom_native_gpu_oneapi") {
  const f = fixture_1(t), cpu = f.put("core/cpu-core.a", "core"), gpu = f.put("gpu/compiler.o", "gpu");
  const receipt = (file, kind) => ({ objectSha256: fileHash(file), sourceState: nativeSourceInputs(f.root, kind) });
  const core = { portable: true, ...receipt(cpu, "cpu") }, graph = { factory, object: gpu, ...receipt(gpu, "gpu") };
  const save = () => {
    f.put("core/inputs.json", JSON.stringify(core));
    return f.put("gpu/result.json", JSON.stringify(graph));
  };
  const record = save(), factories = [ factory ];
  const inputs = { objects: [{ object: gpu }], receipts: [ record ], sdkObjects: []};
  const admit = () => nativeApplicationInputs(f.root, cpu, inputs, factories);
  return { ...f, cpu, gpu, core, graph, record, save, inputs, factories, admit };
}

test.describe("Shared build source content and membership", () => {
  sourceTest("source traversal order is independent of the host locale", f => {
    const directory = path.join(f.root, "walk");
    for (const name of [ "z", "a", "B" ]) { f.put(path.join("walk", name), "fixture"); }
    /** @type {string[]} */
    const names = [];
    walk(directory, file => names.push(path.basename(file)));
    assert.deepEqual(names, [ "B", "a", "z" ]);
  });
  sourceTest("unchanged sources produce identical content receipts", f => assert.deepEqual(sourceInputs(f.root), sourceInputs(f.root)));
  const engineering = [ "engineering" ], cpu = [ "cpu" ], gpu = [ "gpu" ], native = [ "cpu", "gpu" ];
  const gpuOnly = { stale: gpu, stable: [ "cpu", "engineering" ]};
  editSources("JavaScript-only Engineering changes do not enter native source state",
    [ "mom.js" ], { stable: engineering, after: "changed controller" });
  for (const file of [ "native/core.cpp", "native/core.h", "sycl/kernel.inc", "xmrig/hash.h", "runtime/system-driver.h", "binding.gyp" ]) {
    editSources(`backdated ${file} edits cannot reuse a content receipt`, [ file ],
      { stale: engineering, backdate: true, error: /stale.*rebuild/ });
  }
  editSources("new conditional headers change source membership", [ "sycl/new-header.inc" ], { stale: engineering, after: "new" });
  editSources("removed headers invalidate a receipt", [ "sycl/kernel.inc" ], { stale: engineering, after: null });
  editSources("native receipts also exclude fresh application JavaScript", [ "mom.js" ], { stable: cpu });
  editSources("GPU kernel edits do not invalidate the distinct CPU Core", [ "sycl/kernel.inc" ], { stale: gpu, stable: cpu });
  editSources("backdated ProgPoW include edits invalidate both Engineering and native GPU builds",
    [ "sycl/kawpow/program.inc", "sycl/kawpow/device.inc", "sycl/kawpow/keccak.inc" ],
    { stale: [ "engineering", "gpu" ], before: "before", after: "edited", backdate: true });
  editSources("shared GPU public ABI edits invalidate both Core and kernels", [ "sycl/lib.h" ], { stale: native, after: "changed ABI" });
  editSources("GPU receipts cover the native headers actually included by maintained kernels",
    [ "native/consts.h", "native/job-boundary.h", "native/jit-headers.h", "native/cpu-scheduling.h" ],
    { stale: gpu, before: "before", after: "after" });
  editSources("native build recipe edits invalidate only their selected component",
    [ "scripts/native-gpu-build.js" ], { stale: gpu, after: '"changed recipe";' });
  editSources("Windows Core producer edits invalidate Core without rebuilding Engineering or GPU kernels",
    [ "scripts/build-native-windows-core.js" ], { stale: cpu, stable: [ "gpu", "engineering" ], after: '"changed standalone Core recipe";' });
  editSources("Windows GPU recipe, wrapper, and static ABI edits invalidate only native GPU receipts",
    [ "scripts/build-native-windows-gpu.js", "scripts/build-native-windows-controller.js",
      "scripts/build-native-release.js", "tests/native/dpcpp-static/static-windows.h" ],
    { ...gpuOnly, after: '"changed Windows GPU recipe";' });
  test("Windows GPU source receipts cover every directly imported build helper", () => {
    const graph = nativeSourceInputs(repo, "gpu").graph;
    for (const file of [ "build-native-gpu.js", "native-gpu-build.js", "build-native-windows-gpu.js", "native-sycl-inputs.js" ]) {
      const source = fs.readFileSync(path.join(repo, "scripts", file), "utf8");
      for (const match of source.matchAll(/require\("\.\/([^"\n]+)"\)/g)) {
        const dependency = "scripts/" + match[1] + ".js";
        assert.ok(Object.hasOwn(graph, dependency), "untracked GPU helper from " + file + ": " + dependency);
      }
    }
  });
  editSources("shared source-input changes invalidate both CPU and GPU receipts",
    [ "scripts/build-source-inputs.js" ], { stale: native, after: '"changed shared source input module";' });
  for (const file of [ "scripts/native-pe-audit.js", "scripts/native-jit-link.js" ]) {
    editSources(`backdated ${file} edits invalidate GPU audits without rebuilding Core or Engineering`, [ file ],
      { ...gpuOnly, after: '"changed GPU audit helper";', backdate: true, error: /stale.*rebuild/ });
  }
  editSources("shared native GPU-boundary audit recipes also invalidate the Core receipt",
    [ "sycl/etchash/ethash.cpp", "sycl/etchash/ethash.h", "sycl/sha256.h",
      "scripts/native-compiler-isolation.js", "scripts/native-audit.js" ],
    { stale: cpu, after: '"changed shared input";' });
  sourceTest("unknown scope and unsafe source roots fail before traversal", f => {
    assert.throws(() => nativeSourceInputs(f.root, /** @type {"gpu"} */ ("invalid")), /Unknown/);
    assertThrowsEach(name => sourceInputs(f.root, [ name ], []),
      [ "..", "sycl/../native", "/tmp", "a\\b", "a\0b", "a:b", "" ], /explicit relative/);
  });
  test("large stale receipts produce a small diagnostic, never a source diff", () => {
    assert.throws(() => verifySourceInputs({ large: "x".repeat(1 << 20) }, { files: {}, graph: {}}, "Core"), error =>
      error instanceof Error && error.message.length < 100 && /rebuild/.test(error.message));
  });
  test("a source-directory symlink cannot expand discovery outside the selected source tree", { skip: process.platform === "win32" }, t => {
    const { root } = fixture_1(t);
    withSymlinkSwap(path.join(root, "native"), path.join(root, "native-original"), true,
      () => assert.throws(() => sourceInputs(root), /real directory/));
  });
});

test.describe("Bounded native input and receipt IO", { concurrency: false }, () => {
  test("managed paths overlap their ancestor, including the filesystem root, and exclude siblings", () => {
    const input = path.resolve("sdk"), output = path.join(input, "build");
    assert.ok(buildPathsOverlap(input, output));
    assert.ok(buildPathsOverlap(output, path.parse(input).root));
    assert.ok(buildPathsOverlap(input, input));
    assert.ok(!buildPathsOverlap(input, input + "-other"));
  });
  sourceTest("streamed hashes match independent SHA256", f => assert.equal(fileHash(f.put("payload", "hello")), digest("hello")));
  sourceTest("empty regular files are valid source content", f => assert.equal(fileHash(f.put("empty", "")), digest("")));
  sourceTest("multi-megabyte inputs are read in bounded chunks without readFileSync", (f, t) => {
    const data = Buffer.alloc((2 << 20) + 7, 0x61), file = f.put("large.a", data);
    const read = t.mock.method(fs, "readSync");
    t.mock.method(fs, "readFileSync", () => { throw new Error("Unbounded read"); });
    assert.equal(fileHash(file), digest(data));
    assert.ok(read.mock.calls.every(call => Number(call.arguments[3]) <= (64 << 10)));
  });
  testCases([
    [ "file content changing during hashing is rejected", fileHash, "changing", "old", "more", /changed while hashing/ ],
    [ "receipt growth during reading fails before parsing a partial object", readBuildJson, "changing.json", "{}", " ", /changed during admission/ ],
  ], (t, inspect, name, original, extra, pattern) => {
    const file = fixture_1(t).put(name, original), read = fs.readSync;
    t.mock.method(fs, "readSync", (...args) => {
      const size = Reflect.apply(read, fs, args);
      fs.appendFileSync(file, extra);
      return size;
    }, { times: 1 });
    assert.throws(() => inspect(file), pattern);
  });
  sourceTest("directories cannot be hashed as build files", f => assert.throws(() => fileHash(f.root), /regular file/));
  sourceTest("missing build files fail rather than manufacturing a digest", f => assert.throws(() => fileHash(path.join(f.root, "missing")), /ENOENT/));
  sourceTest("malformed JSON is rejected", f => assert.throws(() => readBuildJson(f.put("bad.json", "{")), SyntaxError));
  sourceTest("empty JSON receipts are not accepted", f => assert.throws(() => readBuildJson(f.put("empty.json", "")), /Invalid/));
  sourceTest("oversized receipts fail before allocating their contents", f => {
    const file = f.put("large.json", "{}"); fs.truncateSync(file, (8 << 20) + 1);
    assert.throws(() => readBuildJson(file), /excessive/);
  });
  sourceTest("directory receipts cannot block admission", f => assert.throws(() => readBuildJson(f.root), /Invalid/));
  sourceTest("valid bounded JSON survives unchanged", f => assert.deepEqual(readBuildJson(f.put("valid.json", '{"value":7}')), { value: 7 }));
  test("field names containing the delimiter cannot impersonate separate required fields", () => {
    const value = { root: "/sdk", receipt: "result.json" };
    assert.equal(requireBuildFields(value, [ "root", "receipt" ], "SDK"), value);
    for (const delimiter of [ ",", "\0" ]) {
      const malformed = { [[ "receipt", "root" ].join(delimiter)]: value };
      assert.equal(hasExactBuildFields(malformed, [ "root", "receipt" ]), false);
      assert.throws(() => requireBuildFields(malformed, [ "root", "receipt" ], "SDK"), /unknown or missing fields/);
    }
  });
  sourceTest("a combined filename cannot impersonate two build directory entries", f => {
    const directory = path.join(f.root, "managed"), combined = f.put("managed/config.json,result.json", "{}");
    const expected = [ "config.json", "result.json" ];
    assert.equal(hasBuildDirectoryEntries(directory, expected), false);
    assert.deepEqual(fs.readdirSync(directory), [ path.basename(combined) ]);
    fs.renameSync(combined, path.join(directory, "config.json"));
    assert.equal(hasBuildDirectoryEntries(directory, expected), false);
    f.put("managed/result.json", "{}");
    assert.equal(hasBuildDirectoryEntries(directory, expected), true);
  });
  sourceTest("stable JSON admission returns the digest of the exact serialized bytes", f => {
    const bytes = '{\n  "value": 7\n}\n', file = f.put("stable.json", bytes);
    assert.equal(verifyStableBuildJson(file, { value: 7 }, "Config"), digest(bytes));
    assert.throws(() => verifyStableBuildJson(file, { value: 8 }, "Config"), /Config is stale/);
    fs.linkSync(file, path.join(f.root, "hardlink.json"));
    assert.throws(() => canonicalBuildFile(file, "Config"), /bounded canonical regular file/);
  });
  test("replacing a receipt during admission invalidates the snapshot", { skip: process.platform === "win32" }, t => {
    const f = fixture_1(t), file = f.put("stable.json", "{}\n"), replacement = f.put("replacement.json", "{}\n"), read = fs.readSync;
    t.mock.method(fs, "readSync", (...args) => {
      fs.renameSync(replacement, file);
      return Reflect.apply(read, fs, args);
    }, { times: 1 });
    assert.throws(() => verifyStableBuildJson(file, {}, "Config"), /changed/);
  });
  test("the receipt digest covers the same bytes that supplied the parsed value", { skip: process.platform === "win32" }, t => {
    const f = fixture_1(t), bytes = '{"value":1}', file = f.put("pinned.json", bytes);
    const pinned = readCanonicalBuildJson(file, 1024, "Config");
    assertFields(pinned, { value: { value: 1 }, sha256: digest(bytes) });

    const replacement = f.put("replacement.json", '{"value":2}'), saved = path.join(f.root, "saved.json");
    mockFileOpen(t, file, open => {
      fs.renameSync(file, saved);
      fs.renameSync(replacement, file);
      const fd = open();
      fs.renameSync(file, replacement);
      fs.renameSync(saved, file);
      return fd;
    });
    assert.throws(() => readCanonicalBuildJson(file, 1024, "Config"), /changed before admission/);
    assert.equal(fileHash(file), pinned.sha256);
  });
  test("failed hashes close their descriptor", t => {
    const file = fixture_1(t).put("fault", "data");
    checkReadFailure(t, () => { throw new Error("read fault"); }, () => fileHash(file), /read fault/);
  });
  test("FIFO inputs are rejected without waiting for a writer", { skip: process.platform === "win32" }, t => {
    const f = fixture_1(t), file = path.join(f.root, "pipe"); assert.equal(spawnSync("mkfifo", [ file ]).status, 0);
    assert.throws(() => fileHash(file), /regular file/); assert.throws(() => readBuildJson(file), /Invalid/);
  });
});

test.describe("Literal compiler dependency rules shared with Engineering", () => {
  const base = path.resolve("/build");
  testCases([
    [ "ordinary compiler dependencies resolve relative to the explicit build cwd",
      "out.o: a.cpp sdk.h\n", [ "a.cpp", "sdk.h" ]],
    [ "line continuations preserve all source and SDK inputs", "out.o: a.cpp \\\n sdk.h\n", [ "a.cpp", "sdk.h" ]],
    [ "escaped spaces remain one filename", "out.o: sdk\\ name/header.h", [ "sdk name/header.h" ]],
    [ "escaped target punctuation cannot split the dependency body", "out\\:name.o: sdk.h", [ "sdk.h" ]],
    [ "Gyp command-first metadata cannot masquerade as dependency paths",
      "cmd_obj := clang -c source.cpp\ndeps_obj := a.cpp sdk.h\n", [ "a.cpp", "sdk.h" ]],
    [ "modern Gyp command assignments also precede ordinary rules and -MP targets",
      "cmd_obj := clang -c a.cpp\nout.o: a.cpp sdk.h\nsdk.h:\n", [ "a.cpp", "sdk.h" ]],
    [ "host and device dependency rules are unioned rather than dropping one",
      "out.o: a.cpp host.h\nout.o: a.cpp device.h\n", [ "a.cpp", "host.h", "device.h" ]],
    [ "compiler -MP phony rules contribute no extra inputs", "out.o: a.cpp sdk.h\nsdk.h:\n", [ "a.cpp", "sdk.h" ]]
  ], (_t, rule, files) => assert.deepEqual(buildDependencies(rule, base), files.map(file => path.resolve(base, file))));
  test("missing rules or bodies fail closed", () => { for (const text of [ "", "out.o:", "no rule", "out.o: a.cpp\nnot a rule" ]) { assert.equal(buildDependencies(text, base), null); } });
  test("Make expansion and unescaped comments are not evaluated", () => { for (const text of [ "out.o: $(SDK)/x.h", "out.o: a.cpp # hidden.h" ]) { assert.equal(buildDependencies(text, base), null); } });
  test("relative base directories never inherit an incidental process cwd", () => { assert.equal(buildDependencies("out.o: a.cpp", "relative"), null); });
  test("oversized dependency metadata is bounded before tokenization", () => { assert.equal(buildDependencies("x".repeat((4 << 20) + 1), base), null); });
});

test.describe("NMake compiler dependencies", () => {
  test("captured native-Windows paths retain backslashes and quoted spaces", t => {
    t.mock.method(path, "isAbsolute", path.win32.isAbsolute);
    t.mock.method(path, "resolve", path.win32.resolve);
    const base = String.raw`C:\repo`, source = String.raw`C:\mom-depfile-371\path with spaces\sample.c`;
    const header = String.raw`C:\mom-depfile-371\path with spaces\fixture header.h`, system = String.raw`C:\sdk\include\base.h`;
    const depfile = 'fixture.o: "' + source + '" \\\r\n  "' + header + '" ' + system + "\r\n";
    assert.deepEqual(buildDependencies(depfile, base, "nmake"), [ source, header, system ]);
  });
  test("ordinary cross-host NMake dependencies preserve relative paths", () => {
    const base = path.resolve("/build");
    assert.deepEqual(buildDependencies('output.o: "sdk dir/header.h" source.cpp\n', base, "nmake"),
      [ path.resolve(base, "sdk dir/header.h"), path.resolve(base, "source.cpp") ]);
  });
  test("clang -MV output resolves a real header whose path contains spaces", { skip: !fs.existsSync("/usr/lib/llvm-21/bin/clang") }, t => {
    const f = fixture_1(t), header = f.put("sdk dir/header file.h", "#define VALUE 1\n");
    const source = f.put("sdk dir/source.c", '#include "header file.h"\nint value = VALUE;\n');
    const result = spawnSync("/usr/lib/llvm-21/bin/clang", [ "-M", "-MV", "-MT", "fixture", source ], { encoding: "utf8", timeout: 10000 });
    assert.equal(result.status, 0, result.stderr); assert.deepEqual(buildDependencies(result.stdout, f.root, "nmake"), [ source, header ]);
  });
  test("malformed, concatenated, or expandable NMake entries fail closed", () => {
    const base = path.resolve("/build");
    for (const text of [ 'out.o: "unterminated', 'out.o: "first"second', 'out.o: ""', "out.o: $(SDK)/header.h", "deps_obj := header.h" ]) {
      assert.equal(buildDependencies(text, base, "nmake"), null, text);
    }
  });
});

test.describe("Native SDK dependency receipts capture actual used headers", () => {
  /** @param {import("node:test").TestContext} t */
  function inputs(t) {
    const f = fixture_1(t), source = f.put("project/source.cpp", "source"), compiler = f.put("sdk/compiler", "tool"), header = f.put("sdk/header.h", "header");
    // GNU depfiles use forward slashes and escape spaces, even on a Windows host.
    const generated = f.put("out/generated.inc", "generated from maintained sources"), depfile = f.put("out/0.d", "out.o: " +
      [ source, header, generated ].map(file => file.replace(/\\/g, "/").replace(/ /g, "\\ ")).join(" ") + "\n");
    // All fixture inputs exist before compilation; compare against their observed clock,
    // not a small guessed margin over the host's differently rounded wall clock.
    const repo = path.join(f.root, "project"), output = path.join(f.root, "out"),
      startedAt = Math.max(Date.now(), ...[ source, compiler, header, generated, depfile ].map(file => fs.statSync(file).ctimeMs)),
      before = buildFileInputs([ compiler ]);
    const finish = (initial = before, started = startedAt) => completeBuildInputs([ depfile ], repo, output, started, initial);
    return { ...f, source, compiler, header, generated, depfile, repo, output, before, startedAt, finish };
  }
  const inputsTest = fixtureTests({}, inputs);
  test("only external SDK inputs supplement already tracked source/generated files", t => {
    // Model a wall clock behind filesystem metadata, as can happen with Windows timer rounding.
    t.mock.method(Date, "now", () => 0);
    const f = inputs(t); assert.deepEqual(f.finish(), buildFileInputs([ f.compiler, f.header ]));
  });
  rejectChanges(inputs, f => f.finish(), [
    [ "compiler changes cannot pass as source-only parity", /SDK input changed/, f => fs.writeFileSync(f.compiler, "different tool") ],
    [ "missing compiler dependency files cannot produce incomplete receipts", /ENOENT/, f => fs.unlinkSync(f.depfile) ],
    [ "missing consumed headers fail before publishing a receipt", /ENOENT/, f => fs.unlinkSync(f.header) ],
    [ "malformed dependency bodies fail instead of silently excluding headers", /Incomplete/,
      f => fs.writeFileSync(f.depfile, "not a dependency rule") ],
    [ "dependency input growth is bounded before reading", /excessive/, f => fs.truncateSync(f.depfile, (4 << 20) + 1) ],
  ]);
  inputsTest("backdated SDK header edits invalidate a completed input receipt", f => {
    const receipt = f.finish(); fs.writeFileSync(f.header, "different header"); fs.utimesSync(f.header, 1, 1);
    assert.throws(() => f.finish(receipt), /SDK input changed/);
  });
  inputsTest("a first-seen header modified during the build is not blessed afterward", f => {
    assert.throws(() => f.finish(f.before, 0), /New native SDK dependency changed/);
  });
  test("SDK aliases under output are resolved before excluding generated output", { skip: process.platform === "win32" }, t => {
    const f = inputs(t), alias = path.join(f.output, "sdk"); fs.symlinkSync(path.join(f.root, "sdk"), alias, "dir");
    fs.writeFileSync(f.depfile, "out.o: " + path.join(alias, "header.h")); assert.deepEqual(f.finish(), buildFileInputs([ f.compiler, f.header ]));
  });
  test("absolute prerequisite paths cannot resolve against the caller cwd", () => { assert.throws(() => buildFileInputs([ "relative" ]), /absolute/); });
  inputsTest("bounded text and JSON receipts share the same regular-file admission", f => {
    assert.equal(readBuildText(f.depfile), fs.readFileSync(f.depfile, "utf8"));
    assert.throws(() => readBuildText(f.output), /Invalid/);
  });
});

const applicationTest = fixtureTests({}, application);
function rejectApplication(name, change, expected) {
  applicationTest(name, f => {
    change(f);
    assert.throws(f.admit, expected);
  });
}

test.describe("Native application source-bound Core and GPU graph admission", () => {
  applicationTest("every selected graph and Core must match source and artifact hashes", f => {
    assert.equal(f.admit().core, f.core.objectSha256); assert.equal(f.admit().portableCore, true);
    assert.equal(f.admit().graphs[0]?.factory, f.graph.factory);
  });
  rejectApplication("legacy Core proof receipts must be rebuilt, not freshly stamped", f => f.put("core/inputs.json", '{"portable":true}'), /Core source inputs.*missing/);
  for (const value of [ false, undefined, "1" ]) {
    rejectApplication("final links reject a non-portable or unproven Core: " + JSON.stringify(value), f => {
      Object.assign(f.core, { portable: value }); f.save();
    }, /portable Core.*rebuild/);
  }
  for (const [ name, file, expected ] of [
    [ "changed Core artifact cannot borrow its source receipt", "core/cpu-core.a", /Core artifact/ ],
    [ "changed GPU artifact cannot borrow its source receipt", "gpu/compiler.o", /GPU object/ ],
    [ "changed GPU includes invalidate the application before linking", "sycl/kernel.inc", /GPU source inputs.*stale/ ],
    [ "changed Core includes invalidate the application before linking", "native/core.h", /Core source inputs.*stale/ ]
  ]) {
    rejectApplication(name, f => f.put(file, "changed"), expected);
  }
  rejectApplication("missing factory receipts cannot silently drop a compiler", f => { f.inputs.receipts = []; }, /every GPU factory/);
  rejectApplication("unknown factories cannot stand in for the maintained factory set", f => { f.graph.factory = "unknown"; f.save(); }, /unknown/);
  rejectApplication("duplicate factory receipts cannot hide another missing graph", f => {
    f.factories.push("mom_native_gpu_dpcpp"); f.inputs.receipts.push(f.record);
  }, /duplicated/);
  rejectApplication("receipts must refer to the actual selected object", f => { f.inputs.objects = [{ object: f.cpu }]; }, /selected object/);
  rejectApplication("relative receipt paths are not resolved through a changing cwd", f => { f.inputs.receipts = [ "gpu/result.json" ]; }, /every GPU factory/);
  rejectApplication("new conditional GPU includes invalidate old receipts", f => f.put("sycl/extra.inc", "new"), /GPU source inputs.*stale/);
  applicationTest("JS-only edits do not require recompiling Core or GPU graphs", f => { const before = f.admit(); f.put("mom.js", "changed"); assert.deepEqual(f.admit(), before); });
  rejectApplication("an unreceipted cached runtime helper cannot enter the factory object list",
    f => f.inputs.objects.push({ object: f.put("runtime-helper.o", "stale") }), /runtime helpers are compiled automatically/);
  rejectApplication("duplicate selected factory objects are rejected before linking", f => f.inputs.objects.push({ object: f.gpu }), /unique source-bound factories/);
});

test.describe("Native application separates SDK artifacts from maintained source objects", () => {
  test("final application rejects duplicate HCF registrations in an admitted ACPP graph", t => {
    const f = application(t, "mom_native_gpu_acpp_cuda"), bytes = Buffer.concat([ Buffer.from(
      "object-id=123\ngenerator=hipSYCL SSCP\nstart=0\nsize=4\n__acpp_hcf_binary_appendix"), Buffer.from([ 0x42, 0x43, 0xc0, 0xde ]) ]);
    f.put("gpu/compiler.o", bytes); f.graph.objectSha256 = fileHash(f.gpu); f.save();
    assert.doesNotThrow(f.admit);
    f.put("gpu/compiler.o", Buffer.concat([ bytes, bytes ])); f.graph.objectSha256 = fileHash(f.gpu); f.save();
    assert.throws(f.admit, /Duplicate HCF object ID 123/);
  });
  applicationTest("empty explicit SDK lists support toolchains whose runtime is entirely archived", f => {
    assert.deepEqual(f.admit().sdk, []);
  });
  applicationTest("SDK object receipts include content hashes", f => {
    const sdk = f.put("sdk/compiler.o", "SDK object"); f.inputs.sdkObjects.push({ object: sdk });
    assert.deepEqual(f.admit().sdk, [{ object: sdk, sha256: fileHash(sdk) }]);
  });
  applicationTest("a changed SDK object changes final-link admission even with unchanged application sources", f => {
    const sdk = f.put("sdk/compiler.o", "before"); f.inputs.sdkObjects.push({ object: sdk });
    const before = f.admit(); f.put("sdk/compiler.o", "after"); assert.notDeepEqual(f.admit(), before);
  });
  const invalid = /Invalid or duplicate/, tooLong = "/" + "x".repeat(4096);
  const bounded = error => error instanceof Error && error.message.length < 100 && /Invalid/.test(error.message);
  for (const [ name, paths, expected ] of [
    [ "SDK artifacts cannot also occupy a source-bound factory slot", f => [ f.gpu ], invalid ],
    [ "duplicate SDK objects are rejected", f => Array(2).fill(f.put("sdk/compiler.o", "SDK")), invalid ],
    [ "relative SDK objects cannot resolve through an incidental working directory", () => [ "relative.o" ], invalid ],
    [ "SDK object paths reject control characters", f => [ path.join(f.root, "newline\n.o") ], invalid ],
    [ "excessive SDK paths fail with a bounded diagnostic before filesystem access", () => [ tooLong ], bounded ],
    [ "missing SDK objects cannot be silently dropped", f => [ path.join(f.root, "missing.o") ], /ENOENT/ ],
    [ "directory SDK inputs cannot be mistaken for object payloads", f => [ f.root ], /regular file/ ]
  ]) {
    rejectApplication(name, f => {
      for (const object of paths(f)) { f.inputs.sdkObjects.push({ object }); }
    }, expected);
  }
  rejectApplication("an excessive SDK list fails before opening its objects",
    f => { f.inputs.sdkObjects = Array(65).fill({ object: "missing" }); }, /bounded SDK/);
  rejectApplication("legacy manifests without an SDK classification fail explicitly",
    f => Reflect.deleteProperty(f.inputs, "sdkObjects"), /explicit bounded SDK/);
});

test.describe("Native application recipe and runtime freshness", () => {
  sourceTest("unchanged runtime sources and recipes produce identical receipts", f => {
    assert.deepEqual(nativeApplicationBuildInputs(f.root), nativeApplicationBuildInputs(f.root));
  });
  const application = [ "application" ];
  for (const file of [ "runtime/host.cpp", "scripts/build-native-application.js", "scripts/build-source-inputs.js",
    "scripts/native-bundle.js", "scripts/native-resources.js", "sycl/cuda-images.cpp", "sycl/cuda-images.h" ]) {
    editSources(`mid-build ${file} edits invalidate application publication`, [ file ], { stale: application, error: /stale.*rebuild/ });
  }
  editSources("backdating the controller recipe cannot keep an old receipt valid",
    [ "scripts/build-native-application.js" ], { stale: application, backdate: true });
  editSources("a newly introduced runtime helper must be compiled into a new application generation",
    [ "runtime/new-helper.cpp" ], { stale: application, after: "new" });
  editSources("controller recipe changes do not invalidate native Core or GPU source receipts",
    [ "scripts/build-native-application.js", "scripts/native-bundle.js" ], { stable: [ "cpu", "gpu" ]});
  editSources("controller recipe changes do not enter Engineering's incremental object graph",
    [ "scripts/build-native-application.js" ], { stable: [ "engineering" ]});
  editSources("JS-only edits still flow through the separate exact application-bundle check", [ "mom.js" ], { stable: application });
});

test.describe("Shared native CUDA image application admission", () => {
  /** @param {import('node:test').TestContext} t */
  function images(t) {
    const f = fixture_1(t), include = f.put("images/cuda-images.inc", "immutable image bytes"), sidecar = f.put("images/cuda-images.inc.json", "source admission fixture");
    const files = fileHashes([ include, sidecar ]);
    const reader = (/** @type {string} */ file, /** @type {string} */ root) => {
      assert.equal(file, include); assert.equal(root, f.root); return { files };
    };
    return { ...f, include, sidecar, files, reader, admit: (/** @type {unknown} */ value = files) => nativeApplicationCudaImages(f.root, value, reader) };
  }
  testValue("non-image applications never invoke image admission",
    assert.equal, () => nativeApplicationCudaImages(repo, undefined, () => { throw new Error("unexpected reader"); }), null);
  const imageTest = fixtureTests({}, images);
  imageTest("one include and adjacent sidecar resolve to one application table", f => {
    assert.deepEqual(f.admit(), { include: f.include, files: f.files });
  });
  for (const value of [ null, [], "bundle.inc" ]) {
    imageTest(`rejects a non-map image claim (${JSON.stringify(value)})`, f => assert.throws(() => f.admit(value), /exact CUDA image hash map/));
  }
  testCases([
    [ "a missing sidecar cannot qualify image bytes", f => ({ [f.include]: f.files[f.include] }), /adjacent sidecar/ ],
    [ "extra files cannot hide among the two admitted image inputs", f => ({ ...f.files, [path.join(f.root, "extra.o")]: "a".repeat(64) }), /adjacent sidecar/ ],
    [ "malformed hashes are rejected before invoking the image reader", f => ({ ...f.files, [f.include]: "invalid" }), /adjacent sidecar/ ],
    [ "the selected map must equal source admission, not merely rehash itself", f => ({ ...f.files, [f.include]: "a".repeat(64) }), /differ from source admission/ ]
  ], (t, claim, expected) => {
    const f = images(t), input = claim(f);
    assert.throws(() => f.admit(input), expected);
  });
  for (const key of [ "include", "sidecar" ]) {
    imageTest(`changed ${key} bytes invalidate admitted images`, f => {
      fs.appendFileSync(f[key], "changed");
      assert.throws(() => f.admit(), /differ from source admission/);
    });
  }
  imageTest("each CUDA receipt must bind both identical admitted files", f => {
    const receipt = { cudaImages: f.include, sdkInputs: { ...f.files }};
    assert.doesNotThrow(() => verifyCudaImageReceiptInputs(receipt, f.files, "dpcpp"));
    delete receipt.sdkInputs[f.sidecar];
    assert.throws(() => verifyCudaImageReceiptInputs(receipt, f.files, "dpcpp"), /does not bind/);
  });
  imageTest("file hashes alone cannot masquerade as the image-mode selection", f => {
    assert.throws(() => verifyCudaImageReceiptInputs({ sdkInputs: f.files }, f.files, "dpcpp"), /does not bind/);
  });
  test("an image-mode factory cannot omit the shared application bundle", t => {
    const f = application(t, "mom_native_gpu_dpcpp");
    Object.assign(f.graph, { cudaImages: "/omitted/cuda-images.inc" }); f.save();
    assert.throws(f.admit, /matching shared application image bundle/);
  });
});

test.describe("Shared native build validation and freezing primitives", { concurrency: false }, () => {
  test("type predicates, digests, and exclusive JSON writes enforce strict boundaries", t => {
    const root = fs.realpathSync(tempDir(t, "mom-build-primitives-"));
    const uuid = "550e8400-e29b-41d4-a716-446655440000";
    for (const [ predicate, valid, invalid ] of [
      [ isSha256, [ "a".repeat(64) ], [ "A".repeat(64), "a".repeat(63), "g".repeat(64), null, 123 ]],
      [ isUuid, [ uuid ], [ uuid.toUpperCase(), "550e8400-e29b-01d4-a716-446655440000", "550e8400-e29b-41d4-0716-446655440000", null ]],
      [ hasControlChar, [ "bad\npath", "bad\x7fpath" ], [ "ok/path", null ]],
      [ isRecord, [{ a: 1 }], [ null, undefined, [], "obj", 7 ]],
    ]) {
      for (const input of valid) { assert.equal(predicate(input), true, predicate.name); }
      for (const input of invalid) { assert.equal(predicate(input), false, predicate.name); }
    }
    assert.equal(sha256Text("hello"), digest("hello"));

    const jsonFile = path.join(root, "out.json");
    writeJsonExclusive(jsonFile, { value: 7 }, 0o444);
    assert.equal(fs.readFileSync(jsonFile, "utf8"), '{\n  "value": 7\n}\n');
    if (process.platform !== "win32") { assert.equal(fs.statSync(jsonFile).mode & 0o777, 0o444); }
    assert.throws(() => writeJsonExclusive(jsonFile, { value: 8 }), /EEXIST/);
  });

  test("safeAbsolutePath, regularInputFile, and validateNamedTools reject unsafe, missing, or symlinked inputs", t => {
    const root = fs.realpathSync(tempDir(t, "mom-input-file-"));
    const script = writeFile(path.join(root, "tool.sh"), "#!/bin/sh\n", 0o644), subdir = mkdir(path.join(root, "dir"));
    assert.equal(safeAbsolutePath(script), true);
    for (const bad of [ "relative/file", "", "/" + "x".repeat(4096), path.join(root, "bad;cmd"), path.join(root, "bad\nline") ]) {
      assert.equal(safeAbsolutePath(bad), false);
      assert.throws(() => regularInputFile(bad, "Fixture input"), /must be an absolute path/);
    }
    assert.ok(regularInputFile(script, "Fixture script").isFile());
    assertThrowsEach(file => regularInputFile(file, "Fixture"), [ path.join(root, "missing"), subdir ], /must be a canonical regular file/);
    if (process.platform !== "win32") {
      assert.throws(() => regularInputFile(script, "Fixture exec", { executable: true }), /EACCES/);
      fs.chmodSync(script, 0o755);
      assert.ok(regularInputFile(script, "Fixture exec", { executable: true }).isFile());
      const alias = path.join(root, "alias.sh"), dangling = path.join(root, "dangling.sh");
      fs.symlinkSync(script, alias);
      fs.symlinkSync(path.join(root, "absent"), dangling);
      assertThrowsEach(file => regularInputFile(file, "Fixture"), [ alias, dangling ], /must be a canonical regular file/);
    }
    assert.deepEqual(validateNamedTools({ cc: script }, [ "cc" ], "Bad tools"), { cc: script });
    assertThrowsEach(tools => validateNamedTools(tools, [ "cc" ], "Bad tools"), [{ cc: script, extra: script }, { cc: "rel" }], /Bad tools/);
  });

  test("checkManagedRoot validates expected subdirs and files and rejects extra or symlinked entries", t => {
    const root = fs.realpathSync(tempDir(t, "mom-managed-root-")), target = path.join(root, "managed");
    const check = options => checkManagedRoot(target, [ "bin" ], [ "result.json" ], "Managed", options);
    assert.equal(check({ allowMissing: true }), false);
    assert.throws(check, /not a canonical directory/);

    fs.mkdirSync(path.join(target, "bin"), { recursive: true });
    fs.writeFileSync(path.join(target, "result.json"), "{}\n");
    assert.equal(check(), true);

    fs.writeFileSync(path.join(target, "extra.txt"), "extra");
    assert.throws(check, /unknown entries/);
    fs.unlinkSync(path.join(target, "extra.txt"));
    fs.rmdirSync(path.join(target, "bin"));
    fs.writeFileSync(path.join(target, "bin"), "not-a-dir");
    assert.throws(check, /not a canonical directory/);
  });

  test("runLoggedSdkStage writes exclusive argv/logs and fails closed on pre-existing log or nonzero status", t => {
    const root = fs.realpathSync(tempDir(t, "mom-logged-stage-")), output = path.join(root, "sdk");
    mkdir(path.join(output, "logs"));
    const okCmd = [ process.execPath, "-e", "process.stdout.write('out\\n');process.stderr.write('err\\n');" ];
    const stage = (cmd, name) => runLoggedSdkStage(cmd, root, process.env, output, name, "Fixture", 10000);
    stage(okCmd, "configure");
    assert.deepEqual(readJson(path.join(output, "logs/configure.json")), okCmd);
    const log = fs.readFileSync(path.join(output, "logs/configure.log"), "utf8");
    assertMatches(log, [ /out/, /err/ ]);
    assert.throws(() => stage(okCmd, "configure"), /EEXIST/);
    assert.throws(() => stage([ process.execPath, "-e", "process.exit(2)" ], "build"), /Fixture stage failed: build/);
  });

  test("regularFileSnapshot, verifyFileSnapshot, and freezeDirectoryTree guard metadata, symlinks, and read-only modes", { skip: process.platform === "win32" }, t => {
    const root = fs.realpathSync(tempDir(t, "mom-snapshot-freeze-")), tree = path.join(root, "tree");
    const outside = writeFile(path.join(root, "outside.txt"), "keep-writable", 0o644), link = path.join(tree, "link.txt");
    const file = writeFile(path.join(tree, "bin/tool"), "exec-bytes", 0o755), data = writeFile(path.join(tree, "data.txt"), "data-bytes", 0o644);
    fs.symlinkSync(outside, link);

    const snapshot = regularFileSnapshot(data, "Snapshot fixture");
    verifyFileSnapshot(snapshot, "Snapshot fixture");
    fs.chmodSync(data, 0o600);
    assert.throws(() => verifyFileSnapshot(snapshot, "Snapshot fixture"), /Snapshot fixture changed/);
    fs.chmodSync(data, snapshot.stat.mode & 0o777);
    const updated = regularFileSnapshot(data, "Snapshot fixture");
    fs.linkSync(data, path.join(root, "hardlink.txt"));
    assert.throws(() => verifyFileSnapshot(updated, "Snapshot fixture"), /not a bounded canonical regular file/);
    fs.unlinkSync(path.join(root, "hardlink.txt"));

    const originalData = regularFileSnapshot(data, "Post-hash fixture");
    mockFileOpen(t, data, open => {
      const fd = open();
      fs.unlinkSync(data);
      fs.symlinkSync(outside, data);
      return fd;
    });
    assert.throws(() => verifyFileSnapshot(originalData, "Post-hash fixture"), /changed|not a bounded/);
    fs.unlinkSync(data);
    fs.writeFileSync(data, "data-bytes", { mode: 0o644 });

    assert.throws(() => freezeDirectoryTree(link), /Cannot freeze non-directory/);
    const treeAlias = path.join(root, "tree-alias");
    fs.symlinkSync(tree, treeAlias, "dir");
    assert.throws(() => freezeDirectoryTree(treeAlias), /Cannot freeze non-directory/);

    freezeDirectoryTree(tree);
    for (const [ name, expected ] of [[ file, 0o555 ], [ data, 0o444 ], [ path.dirname(file), 0o555 ], [ tree, 0o555 ], [ outside, 0o644 ]]) {
      assert.equal(fs.lstatSync(name).mode & 0o777, expected, name);
    }
  });
});
