"use strict";

const { test, assert, fs, path, spawnSync, assertRows, directoryTest, fixtureTest, tempDir, assertThrowsEach,
  suiteBinary, testRejections, testRows, cppWarnings, expectRun, writeFile, editJson, readJson, writeJson,
  repo: repo_1, assertIncludes, fileHashes, mkdir, testThrows, writeArchive, fixtureTests,
  withSymlinkSwap } = require("./common/host-test");
const { fileHash, sourceInputs } = require("../scripts/build-source-inputs");
const { coffSectionPayloads, coffExternalFallbacks } = require("../scripts/native-compiler-isolation");
const gpu = require("../scripts/build-native-windows-gpu");
const { adapterDefinitions, windowsDriverRequirements, windowsRuntimeLinks, adapterSdkInputs,
  prepareWindowsAdapters, windowsBindingProbe,
  windowsAdapterRecipe } = require("../scripts/prepare-native-windows-adapters");
const { windowsDriverBindings, windowsTypedDriverAliases: windowsTypedDriverAliases_1, windowsDpcppLinks,
  windowsDpcppProducerInputs, exportWindowsDpcppComponent, windowsDpcppComponentInputs, windowsDpcppSdkInputs,
  stageWindowsDpcppComponent, matchWindowsDpcppComponent } = require("../scripts/native-windows-dpcpp-component");
const { windowsStaticSdkPlan, windowsStaticSdkFiles,
  windowsStaticSdkRecipe } = require("../scripts/build-native-windows-sdk");
const { sdkComponents, sdkSourceFiles } = require("../scripts/prepare-native-sdk-sources");
const { windowsControllerConfig, coffObject, required, fixture: fixture_1,
  vendorNvrtcFixture } = require("./common/local-native-windows");
const hostComponentReader = require("../scripts/native-windows-host-component");
const { linkCommand, explicitInputFiles } = require("../scripts/build-native-windows-controller");
const { verifyWindowsApplicationFiles } = require("../scripts/native-windows-application");
const nvrtcProducer = require("../scripts/prepare-native-nvrtc-sdk");

const { profileGateNames, inspectWindowsWrapper, transformWindowsWrapper, extractSpecializationIds,
  verifyWindowsHostRetention, windowsDeviceLinkArgs } = gpu;
const { deviceLinkArgs } = require("../scripts/build-native-gpu");
const { windowsHipBindings, windowsHipAliases,
  windowsTypedDriverAliases } = require("../scripts/native-windows-dpcpp-component");
const { auditWindowsLinkMap } = require("../scripts/native-windows-application");
const { buildNativeArtifact } = require("../scripts/build-release");
const core = require("../scripts/build-native-windows-core");
const controller = require("../scripts/build-native-windows-controller");
const packer = require("../scripts/pack-native-executable");

const gyp = fs.readFileSync(path.join(__dirname, "../binding.gyp"), "utf8");


function regularFile(file) { return Boolean(file && fs.statSync(file, { throwIfNoEntry: false })?.isFile()); }

function specializationId(prefix, name) { return "uid" + prefix + "____" + name; }

function writeFixture(file, contents) { fs.writeFileSync(file, contents, { flag: "wx" }); }

function discoverCommand(names, pathValue) {
  const lookup = spawnSync(process.platform === "win32" ? "where.exe" : "which", names, { encoding: "utf8", timeout: 5000,
    env: { ...process.env, PATH: pathValue }});
  if (lookup.status !== 0 || typeof lookup.stdout !== "string") { return undefined; }
  const candidate = lookup.stdout.split(/\r?\n/)[0]?.trim();
  return candidate && path.isAbsolute(candidate) && regularFile(candidate) ? candidate : undefined;
}

function discoverToolchain() {
  const configured = process.env["MOM_TEST_LLVM_BIN"], suffix = process.platform === "win32" ? ".exe" : "";
  const bin = configured ? path.resolve(configured) : undefined, searchPath = process.env["PATH"] || "";
  const command = (name) => {
    if (!bin) { return discoverCommand([ name + suffix, name ], searchPath); }
    const candidate = path.join(bin, name + suffix);
    return regularFile(candidate) ? candidate : undefined;
  };
  const clang = command("clang") || command("clang-cl"), llvmObjcopy = command("llvm-objcopy"), llvmReadobj = command("llvm-readobj"), llvmNm = command("llvm-nm");
  if (!clang || !llvmObjcopy || !llvmReadobj || !llvmNm || ![ clang, llvmObjcopy, llvmReadobj, llvmNm ].every(regularFile)) { return undefined; }
  return { clang, tools: { llvmObjcopy, llvmReadobj, llvmNm }, bin: bin || path.dirname(clang) };
}

const toolchain = discoverToolchain(), configuredWala = process.env["MOM_TEST_WALA_WRAPPER"];
const wala = configuredWala && path.isAbsolute(configuredWala) && regularFile(configuredWala) ? configuredWala : undefined;
const llvmSkip = toolchain ? false : "LLVM toolchain unavailable; install discoverable LLVM tools or set MOM_TEST_LLVM_BIN";
const walaSkip = !toolchain ? llvmSkip : wala ? false : "Wala audit input not configured; set MOM_TEST_WALA_WRAPPER";

function readSectionNames(file, cwd) {
  const result = spawnSync(toolchain.tools.llvmReadobj, [ "--sections", file ], { cwd, encoding: "utf8", timeout: 30000 });
  assert.equal(result.status, 0, result.error?.message || result.stderr);
  return [ ...(result.stdout || "").matchAll(/(?:^|\n)\s{2}Section \{\n([\s\S]*?)\n\s{2}\}/g) ].map(match => {
    const block = match[1] || "", name = block.match(/^\s*Name:\s*(.*?)\s*$/m)?.[1]?.replace(/\s+\([0-9A-Fa-f ]+\)$/, "").trim(), number = Number(block.match(/^\s*Number:\s*(\d+)\s*$/m)?.[1]);
    assert.ok(name && Number.isSafeInteger(number) && number > 0, "LLVM section metadata must be complete");
    return { name, number };
  });
}

function compileFixture(source, output, cwd) {
  const env = { ...process.env, PATH: toolchain.bin + path.delimiter + (process.env["PATH"] || "") }, clangName = path.basename(toolchain.clang).toLowerCase();
  const compileArgs = clangName.startsWith("clang-cl") ? [ "/nologo", "/c", source, "/Fo" + output, "/clang:-target=x86_64-pc-windows-msvc", "/clang:-fno-stack-protector" ] :
    [ "-target", "x86_64-pc-windows-msvc", "-c", "-O0", "-fno-stack-protector", "-fno-asynchronous-unwind-tables", source, "-o", output ];
  const compiled = spawnSync(toolchain.clang, compileArgs, { cwd, encoding: "utf8", timeout: 30000, env });
  assert.equal(compiled.status, 0, compiled.error?.message || compiled.stderr);
}

function retentionFixture(t) {
  if (!toolchain) { throw new Error("LLVM toolchain unexpectedly unavailable"); }
  const directory = tempDir(t, "mom-host-retention-");
  const source = path.join(directory, "retention.c"), original = path.join(directory, "original.obj"), retained = path.join(directory, "retained.obj");
  writeFixture(source, [
    "__attribute__((section(\"__CLANG_OFFLOAD_BUNDLE__sycl-spir64\"), used)) static const unsigned char offload_data[4] = {1, 2, 3, 4};",
    "__attribute__((used, noinline)) int retained_code(int value) { return value + 7; }",
  ].join("\n") + "\n");
  compileFixture(source, original, directory);
  const removed = readSectionNames(original, directory).find(section => section.name === "__CLANG_OFFLOAD_BUNDLE__sycl-spir64");
  if (!removed) { throw new Error("headerless fixture must contain its offload-like section"); }
  const copied = spawnSync(toolchain.tools.llvmObjcopy, [ "--remove-section=" + removed.name, original, retained ], { cwd: directory, encoding: "utf8", timeout: 30000 });
  assert.equal(copied.status, 0, copied.error?.message || copied.stderr);
  assert.ok(fs.statSync(retained).isFile());
  assert.ok(coffSectionPayloads(original).length > coffSectionPayloads(retained).length);
  return { directory, original, retained, removedNumber: removed.number, removedName: removed.name };
}

function mutateTextPayload(file) {
  const data = fs.readFileSync(file), count = data.readUInt16LE(2), table = 20;
  for (let index = 0; index < count; index++) {
    const section = table + index * 40, name = data.subarray(section, section + 8).toString("ascii").replace(/\0.*$/, ""), bytes = data.readUInt32LE(section + 16), offset = data.readUInt32LE(section + 20);
    if (name === ".text" && bytes > 0 && offset > 0 && offset < data.length) { data[offset] = (data[offset] || 0) ^ 1; fs.writeFileSync(file, data); return; }
  }
  throw new Error("Headerless fixture has no mutable .text payload");
}

function fixtureSource() {
  return [
    "extern void sycl_register(void *) __asm__(\"__sycl_register_lib\");",
    "extern void sycl_unregister(void *) __asm__(\"__sycl_unregister_lib\");",
    "extern int register_exit(void (*)(void)) __asm__(\"atexit\");",
    "extern const char descriptor[] __asm__(\".sycl_offloading.descriptor\");",
    "void descriptor_reg(void) __asm__(\"sycl.descriptor_reg\");",
    "void descriptor_reg(void) {}",
    "void descriptor_unreg(void) __asm__(\"sycl.descriptor_unreg.atexit\");",
    "void descriptor_unreg(void) {}",
    "__attribute__((section(\".rdata\"), used)) const char descriptor[8] __asm__(\".sycl_offloading.descriptor\") = {0};",
    "__attribute__((section(\"__CLANG_OFFLOAD_BUNDLE__sycl-spir64\"), used)) const char image_data[8] __asm__(\".sycl_offloading.0.data\") = {1};",
    "__attribute__((section(\".tgtimg\"), used)) const char image_info[8] __asm__(\".sycl_offloading.0.info\") = {2};",
    "__attribute__((section(\".text.startup\"), used, noinline)) void wrapper_startup(void) {",
    "  sycl_unregister((void *)descriptor); sycl_register((void *)descriptor); register_exit(descriptor_unreg);",
    "}",
    "typedef void (*startup_fn)(void);",
    "__attribute__((section(\".CRT$XCA00001\"), used)) startup_fn const startup_pointer = descriptor_reg;",
  ].join("\n") + "\n";
}

test.describe("Windows SYCL wrapper transform", () => {
  test("profile gates stay inside the maintained dispatcher contract", () => {
    assert.deepEqual(profileGateNames("dpcpp-opencl"), { key: "dpcpp_opencl", register: "mom_native_register_dpcpp_opencl", unregister: "mom_native_unregister_dpcpp_opencl" });
    assert.throws(() => profileGateNames("acpp-hip"), /registration profile/);
  });

  test("real generated COFF fixture is transformed with source and image hashes", { skip: llvmSkip }, (t) => {
    if (!toolchain) { throw new Error("LLVM toolchain unexpectedly unavailable"); }
    const directory = tempDir(t, "mom-wrapper-coff-");
    const source = path.join(directory, "fixture.c"), input = path.join(directory, "fixture.obj"), output = path.join(directory, "fixture-xcu.obj"), manifestPath = path.join(directory, "manifest.json");
    writeFixture(source, fixtureSource());
    compileFixture(source, input);
    const beforeHash = fileHash(input), manifest = transformWindowsWrapper({ input, output, profile: "dpcpp", sourceFiles: [ source ], manifestPath, tools: toolchain.tools });
    assert.equal(fileHash(input), beforeHash);
    assert.equal(manifest.renamedSection.from, ".CRT$XCA00001"); assert.equal(manifest.renamedSection.to, ".CRT$XCU99999");
    assert.deepEqual(manifest.plan.args, [ "--redefine-sym", "__sycl_register_lib=mom_native_register_dpcpp", "--redefine-sym", "__sycl_unregister_lib=mom_native_unregister_dpcpp" ]);
    assertRows([ ".sycl_offloading.0.data", ".sycl_offloading.0.info" ], (image) =>
      assert.equal(manifest.imageHashes.before[image]?.sha256, manifest.imageHashes.after[image]?.sha256));
    assert.equal(JSON.parse(fs.readFileSync(manifestPath, "utf8")).output.sha256, fileHash(output));
    assert.deepEqual(inspectWindowsWrapper(output, toolchain.tools, "output", "dpcpp").gates.register, "mom_native_register_dpcpp");
  });

  directoryTest("wrapper tool failures retain useful bounded diagnostics", "mom-wrapper-tool-fault-", (directory) => {
    const input = path.join(directory, "fixture.obj"); fs.writeFileSync(input, "not inspected because the tool fails");
    const tools = { llvmObjcopy: process.execPath, llvmReadobj: process.execPath, llvmNm: process.execPath };
    assert.throws(() => inspectWindowsWrapper(input, tools, "input", "dpcpp"), error => {
      assert.ok(error instanceof Error); assert.match(error.message, /llvm-readobj failed.*--file-headers/s); assert.ok(error.message.length < 2300); return true;
    });
  });

  test("wrapper audit bounds scratch copies and streams section payloads", { skip: llvmSkip }, t => {
    if (!toolchain) { throw new Error("LLVM toolchain unavailable"); }
    const directory = tempDir(t, "mom-wrapper-scratch-");
    const source = path.join(directory, "fixture.c"), input = path.join(directory, "fixture.obj"), output = path.join(directory, "output.obj");
    fs.writeFileSync(source, fixtureSource());
    const built = spawnSync(toolchain.clang, [ "-target", "x86_64-pc-windows-msvc", "-c", "-O0", "-fno-stack-protector", source, "-o", input ], { encoding: "utf8", timeout: 30000 });
    assert.equal(built.status, 0, built.stderr);
    const copy = fs.copyFileSync, read = fs.readFileSync;
    let maximumCopies = 0;
    // Instrument actual LLVM transforms: no large fixture, tmpfs mount or GPU is needed.
    fs.copyFileSync = (from, to, flags) => {
      copy(from, to, flags); const parent = path.dirname(to.toString());
      if (/^mom-windows-wrapper-[A-Za-z0-9]+$/.test(path.basename(parent))) {
        maximumCopies = Math.max(maximumCopies, fs.readdirSync(parent).filter(n => n.endsWith(".obj")).length);
      }
    };
    fs.readFileSync = (file, options) => {
      assert.doesNotMatch(file.toString(), /mom-windows-wrapper-[A-Za-z0-9]+[/\\][^/\\]+\.bin$/, "section payloads must be hashed in bounded chunks");
      return read(file, options);
    };
    try { transformWindowsWrapper({ input, output, profile: "dpcpp", tools: toolchain.tools }); } finally { fs.copyFileSync = copy; fs.readFileSync = read; }
    assert.equal(maximumCopies, 1, "section count must not multiply the full-object scratch footprint");
  });

  test("the maintained Wala wrapper passes the same module API and image-symbol checks", { skip: walaSkip }, (t) => {
    const input = wala;
    if (!toolchain || !input) { throw new Error("Wala audit prerequisites unexpectedly unavailable"); }
    const directory = tempDir(t, "mom-wrapper-wala-");
    const output = path.join(directory, "walahash-wrapper-xcu.obj");
    const beforeHash = fileHash(input), before = inspectWindowsWrapper(input, toolchain.tools, "input", "dpcpp");
    const manifest = transformWindowsWrapper({ input, output, profile: "dpcpp", tools: toolchain.tools });
    assert.equal(fileHash(input), beforeHash); assert.equal(before.imageSections[".sycl_offloading.0.data"], "__CLANG_OFFLOAD_BUNDLE__sycl-spir64");
    assert.equal(before.imageSections[".sycl_offloading.0.info"], ".tgtimg");
    assert.equal(manifest.imageHashes.before[".sycl_offloading.0.data"]?.sha256, manifest.imageHashes.after[".sycl_offloading.0.data"]?.sha256);
    assert.equal(manifest.imageHashes.before[".sycl_offloading.0.info"]?.sha256, manifest.imageHashes.after[".sycl_offloading.0.info"]?.sha256);
    assert.equal(inspectWindowsWrapper(output, toolchain.tools, "output", "dpcpp").gates.unregister, "mom_native_unregister_dpcpp");
  });

  test("real object mutations fail closed for unknown CRT and missing unregister", { skip: walaSkip }, (t) => {
    const input = wala;
    if (!toolchain || !input) { throw new Error("Wala audit prerequisites unexpectedly unavailable"); }
    const directory = tempDir(t, "mom-wrapper-negative-");
    const renamed = path.join(directory, "renamed.obj"), missing = path.join(directory, "missing.obj");
    transformWindowsWrapper({ input, output: renamed, profile: "dpcpp", tools: toolchain.tools });
    assert.throws(() => inspectWindowsWrapper(renamed, toolchain.tools, "input", "dpcpp"), /CRT/);
    const copied = spawnSync(toolchain.tools.llvmObjcopy, [ "--redefine-sym", "__sycl_unregister_lib=wrong_unregister", input, missing ], { encoding: "utf8", timeout: 30000 });
    assert.equal(copied.status, 0, copied.error?.message || copied.stderr);
    assert.throws(() => inspectWindowsWrapper(missing, toolchain.tools, "input", "dpcpp"), /startup|imports/);
  });
});

test.describe("Windows SYCL device-link recipe", () => {
  const object = path.resolve("/build/1.o"), output = path.resolve("/build/device.o");

  test("reuses maintained optimization, size_t, split and post-link controls", () => {
    const linux = deviceLinkArgs(gyp, undefined, [ object ], output, "oneapi");
    const windows = windowsDeviceLinkArgs(gyp, undefined, [ object ], output, "oneapi");
    assert.deepEqual(windows, [ "--target=x86_64-pc-windows-msvc", "-mno-incremental-linker-compatible",
      ...linux.filter((flag) => flag !== "-fPIC") ]);
    assert.equal(windows.filter(flag => flag === "-mno-incremental-linker-compatible").length, 1);
    for (const flag of [ "-std=c++20", "-O3", "-fno-sycl-id-queries-fit-in-int", "-fsycl-device-code-split=per_kernel",
      "-fsycl-targets=spir64", "-fsycl-link", "-nolibsycl" ]) { assert.ok(windows.includes(flag), flag); }
    assert.ok(linux.includes("-fPIC"));
    assert.equal(windows[0], "--target=x86_64-pc-windows-msvc");
    assert.ok(!windows.includes("-fPIC"));
    assert.doesNotMatch(windows.join(" "), /(?:^|\s)-save-temps(?:=|\s|$)/);
    assert.doesNotMatch(windows.join(" "), /(?:^|\s)-l(?:sycl|sycl9)(?:\s|$)/);
    assert.doesNotMatch(linux.join(" "), /--target=x86_64-pc-windows-msvc/);
  });

  test("inherits maintained path and profile validation", () => {
    assert.throws(() => windowsDeviceLinkArgs(gyp, undefined, [ "relative/object.o" ], output, "oneapi"), /absolute/);
    assert.throws(() => windowsDeviceLinkArgs(gyp, undefined, [ object, object ], output, "oneapi"), /unique absolute/);
    assert.throws(() => windowsDeviceLinkArgs(gyp, undefined, [ object ], output, "unknown"), /compiler profile/);
  });
});

test.describe("Windows host retention payload gate", { skip: llvmSkip }, () => {
  test("accepts removal of exactly one headerless offload-like section", (t) => {
    const selected = retentionFixture(t), receipt = verifyWindowsHostRetention(selected.original, selected.retained, [ selected.removedNumber ]);
    assert.equal(receipt.input.sha256, fileHash(selected.original));
    assert.equal(receipt.output.sha256, fileHash(selected.retained));
    assert.equal(receipt.removedSectionCount, 1);
    assert.deepEqual(receipt.removedSectionNumbers, [ selected.removedNumber ]);
    assert.equal(receipt.originalSectionCount, receipt.retainedSectionCount + 1);
  });

  test("rejects a mutation of a kept code section", (t) => {
    const selected = retentionFixture(t), mutated = path.join(selected.directory, "mutated.obj");
    fs.copyFileSync(selected.retained, mutated);
    mutateTextPayload(mutated);
    assert.throws(() => verifyWindowsHostRetention(selected.original, mutated, [ selected.removedNumber ]), /changed a kept section payload or flags/);
  });

  fixtureTest("rejects duplicate, out-of-range, and mismatched removal counts", retentionFixture, (selected) => {
    assert.throws(() => verifyWindowsHostRetention(selected.original, selected.retained, [ selected.removedNumber, selected.removedNumber ]), /unique positive integers/);
    assert.throws(() => verifyWindowsHostRetention(selected.original, selected.retained, [ 0 ]), /unique positive integers/);
    assert.throws(() => verifyWindowsHostRetention(selected.original, selected.retained, [ coffSectionPayloads(selected.original).length + 1 ]), /out of range/);
    assert.throws(() => verifyWindowsHostRetention(selected.original, selected.retained, []), /section count mismatch/);
  });
});

test.describe("Windows SYCL specialization-ID extractor", () => {
  const cecPrefix = "cec57e5d403672c0", fcPrefix = "fc6601124dd1a01c";
  const program = (prefix) => specializationId(prefix, "ZN10mom_testL7programE");
  const dag = (prefix) => specializationId(prefix, "ZN10mom_testL3dagE");
  const writeObject = (t, contents) => {
    const file = path.join(tempDir(t, "mom-specialization-gate-"), "object.obj");
    writeFixture(file, contents);
    return file;
  };

  test("extracts sorted, deduplicated stable IDs and accepts empty objects", (t) => {
    const ids = [ program(fcPrefix), dag(fcPrefix) ];
    assert.deepEqual(extractSpecializationIds(writeObject(t, Buffer.from(ids.concat(ids[0]).join("\0")))), ids.slice().sort());
    assert.deepEqual(extractSpecializationIds(writeObject(t, Buffer.from("ordinary host bytes\0"))), []);
  });

  test("scans NUL-padded objects without splitting every padding byte into an array", (t) => {
    const padded = Buffer.alloc(8 << 20), id = program(fcPrefix);
    padded.write(id, padded.length - id.length - 1, "ascii");
    assert.deepEqual(extractSpecializationIds(writeObject(t, padded)), [ id ]);
  });

  test("rejects unsupported or malformed stable names", (t) => {
    assert.throws(() => extractSpecializationIds(writeObject(t, "uid" + cecPrefix + "____Qunsupported\0")), /Malformed or unsupported specialization ID/);
    assert.throws(() => extractSpecializationIds(writeObject(t, "uid" + cecPrefix + "____ZN10mom_testL3bad!\0")), /Malformed or unsupported specialization ID/);
  });

  test("rejects oversized, non-regular, and relative inputs", (t) => {
    const directory = tempDir(t, "mom-specialization-large-"), host = path.join(directory, "host.obj");
    const descriptor = fs.openSync(host, "w");
    try { fs.ftruncateSync(descriptor, 256 * 1024 * 1024 + 1); } finally { fs.closeSync(descriptor); }
    assert.throws(() => extractSpecializationIds(host), /bounded regular file|bounded input size/);
    assert.throws(() => extractSpecializationIds(directory), /bounded regular file/);
    assert.throws(() => extractSpecializationIds("relative-host.obj"), /absolute path/);
  });
});

const repo = path.resolve(__dirname, ".."), source = path.join(__dirname, "logic/windows-hip-driver.cpp");

test.describe("Native Windows HIP system-driver boundary", () => {
  const args = [ "-std=c++17", "-O2", ...cppWarnings, "-Wno-cast-function-type", "-D_WIN32",
    "-I", path.join(__dirname, "logic/windows-driver"), "-I", repo, source ];
  const fixture = process.platform === "linux" ? suiteBinary("mom-windows-hip-driver-", args, { compiler: "c++", flags: []}) : null;
  for (const [ mode, name ] of [
    "static initialization performs no driver lookup", "absent driver reports no device without changing outputs",
    "absent driver returns a stable diagnostic string", "absent export never fabricates success",
    "real status and output pass through unchanged", "real diagnostic strings pass through unchanged",
    "one System32 module serves all HIP exports", "resolved exports are cached", "failed module lookup stays cached",
    "CUDA and NVML still resolve their separate fixed System32 libraries",
  ].entries()) {
    test(name, { skip: process.platform !== "linux" }, () => {
      expectRun(fixture.executable, [ String(mode) ], { timeout: 5000 });
    });
  }
  for (const [ name, flags, output, error ] of [
    [ "new result types require an explicit reviewed missing-driver policy", [ ...args, "-DMOM_TEST_UNSUPPORTED_RESULT" ],
      "unsupported", /Review the missing-driver fallback/ ],
    [ "Linux cannot accidentally opt into dynamic HIP application-library loading", args.filter(arg => arg !== "-D_WIN32"),
      "linux", /HIP system-driver bridge is Windows-only/ ],
  ]) {
    test(name, { skip: process.platform !== "linux" }, () => {
      const built = spawnSync("c++", [ ...flags, "-o", path.join(fixture.directory, output) ], { encoding: "utf8", timeout: 30000 });
      assert.notEqual(built.status, 0);
      assert.match(built.stderr, error);
    });
  }
  const metadata = "Import {\n  Name: amdhip64_7.dll\n  ImportLookupTableRVA: 0x123\n  ImportAddressTableRVA: 0x456\n  Symbol: hipGetDeviceCount (1)\n  Symbol: hipGetErrorString (2)\n}\n";
  test("bindings use official SDK signatures rather than maintaining driver prototypes", () => {
    const result = windowsHipBindings(metadata);
    assert.deepEqual(result.names, [ "hipGetDeviceCount", "hipGetErrorString" ]);
    assert.match(result.source, /decltype\(&::hipGetDeviceCount\) __imp_hipGetDeviceCount/);
    assert.match(result.source, /WindowsHipCall<decltype\(&::hipGetErrorString\)>/);
    assert.ok(result.source.indexOf("#define __HIP_DISABLE_CPP_FUNCTIONS__") < result.source.indexOf("#include"));
    assert.doesNotMatch(result.source, /LoadLibrary|GetProcAddress|\.dll|hipError_t/);
  });
  test("ordinary OS imports do not become driver bindings or lookup paths", () => {
    assert.deepEqual(windowsHipBindings(metadata + "Import {\n  Name: KERNEL32.dll\n  Symbol: Sleep (42)\n}\n").names, windowsHipBindings(metadata).names);
  });
  testRejections("missing, duplicate, old-version and delayed driver imports fail closed",
    windowsHipBindings,
    () => [ "", metadata + metadata, metadata.replace("amdhip64_7.dll", "amdhip64_6.dll"), metadata.replace("Import {", "DelayImport {") ], /Windows HIP|AMD HIP/);
  testRejections("unknown, ordinal-only, duplicate and source-injecting symbols cannot produce code",
    symbol => windowsHipBindings(metadata.replace("Symbol: hipGetDeviceCount (1)", symbol)), [
      "Symbol: #1 (1)", "Symbol: otherApi (1)", "Symbol: hipBad;code (1)",
      "Symbol: hipGetDeviceCount (1)\n  Symbol: hipGetDeviceCount (1)",
    ], /Unsupported Windows HIP/);
  test("overlarge metadata and missing discovery are rejected", () => {
    assert.throws(() => windowsHipBindings(" ".repeat((4 << 20) + 1)), /Invalid Windows HIP/);
    assert.throws(() => windowsHipBindings(metadata.replace("Symbol: hipGetDeviceCount (1)\n", "")), /retain device discovery/);
  });
  const symbols = [ 0, 1 ].map(index => "mom_hip_thunk_" + index);
  test("direct C calls and import pointers use the exact same generated typed thunk", () => {
    const names = windowsHipBindings(metadata).names, aliases = windowsHipAliases(symbols.map(symbol => symbol + " T 0 0").join("\n"), names);
    assert.deepEqual(aliases, names.map((name, index) => "/alternatename:" + name + "=" + symbols[index]));
  });
  test("missing, duplicated, foreign or excessive thunk mappings fail closed", () => {
    const names = windowsHipBindings(metadata).names, text = symbols.map(symbol => symbol + " T 0 0").join("\n");
    assertThrowsEach(invalid => windowsHipAliases(invalid, names),
      [ "", text + "\n" + symbols[0] + " T 0 0", text.replace("mom_hip_thunk_0", "foreign_thunk_0"),
        text.replace("mom_hip_thunk_0", "mom_hip_thunk_999"), text.replace(" T 0 0", "=injected T 0 0"),
        text.replace(" T 0 0", " D 0 0"), "??$call@$1?mom_hip_name_0@@ T 0 0", " ".repeat((4 << 20) + 1) ], /HIP|thunk/);
  });
  testRows("driver aliases use source-owned names without depending on compiler C++ mangling", [ "hip", "cuda" ], (kind) => {
    const names = kind === "hip" ? [ "hipGetDeviceCount", "hipGetErrorString" ] : [ "cuInit", "nvmlErrorString" ];
    const symbols = names.map((_, index) => "mom_" + kind + "_thunk_" + index);
    const definitions = [ "?unrelated_compiler_private_function@@ T 0 8", ...symbols.map(symbol => symbol + " T 0 8") ].join("\n");
    assert.deepEqual(windowsTypedDriverAliases(definitions, names, kind), names.map((name, index) => "/alternatename:" + name + "=" + symbols[index]));
  });
});

const forbidden = /intrinsics[-_]shim|environ[-_]shim|(?:^|[^A-Za-z0-9])(?:_mm_|p__environ)/i;
function fixture(t, data) {
  const root = tempDir(t, "mom-windows-map-");
  return writeFile(path.join(root, "link.map"), data);
}

function largeMap(t, symbol, chunks, tail) {
  const file = fixture(t, ""), chunk = Buffer.from((symbol + "\n").repeat(4096));
  const fd = fs.openSync(file, "a");
  try {
    for (let i = 0; i < chunks; i++) { fs.writeSync(fd, chunk); }
    if (tail) { fs.writeSync(fd, tail); }
  } finally { fs.closeSync(fd); }
  assert.ok(fs.statSync(file).size > 32 << 20);
  return file;
}

test.describe("Bounded Windows link-map audit", () => {
  test("all bytes and lines are inspected with an exact content digest", t => {
    const file = fixture(t, "header\r\nordinary_symbol\r\nlast_symbol"), result = auditWindowsLinkMap(file, forbidden);
    assert.equal(result.sha256, fileHash(file)); assert.equal(result.lines, 3); assert.equal(result.bytes, fs.statSync(file).size);
  });
  test("a clean map above the old whole-file threshold passes under a small JS heap", t => {
    const file = largeMap(t, "ordinary_native_symbol", 400);
    const source = "const {auditWindowsLinkMap}=require(" + JSON.stringify(require.resolve("../scripts/native-windows-application")) + ");console.log(JSON.stringify(auditWindowsLinkMap(process.argv[1],/forbidden/)));";
    const result = spawnSync(process.execPath, [ "--max-old-space-size=32", "-e", source, file ], { encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20 });
    assert.equal(result.status, 0, result.stderr); assert.equal(JSON.parse(result.stdout).sha256, fileHash(file));
  });
  test("a forbidden symbol spanning a read boundary is rejected", t => {
    const file = fixture(t, "x".repeat((64 << 10) - 5) + " intrinsics-shim hidden\n");
    assert.throws(() => auditWindowsLinkMap(file, forbidden), /forbidden shim/);
  });
  test("a forbidden symbol after the old threshold is not skipped", t => {
    const file = largeMap(t, "ordinary_symbol", 600, " environ-shim\n");
    assert.throws(() => auditWindowsLinkMap(file, forbidden), /forbidden shim/);
  });
  test("the final unterminated line receives the same symbol checks", t => {
    const file = fixture(t, "header\n p__environ"); assert.throws(() => auditWindowsLinkMap(file, forbidden), /forbidden shim/);
  });
  test("intrinsic names retain their boundary rule", t => {
    assert.doesNotThrow(() => auditWindowsLinkMap(fixture(t, "name_mm_suffix\n"), forbidden));
    assert.throws(() => auditWindowsLinkMap(fixture(t, " _mm_helper\n"), forbidden), /forbidden shim/);
  });
  test("UTF-8 split across reads does not change content identity", t => {
    const file = fixture(t, "x".repeat((64 << 10) - 1) + "é-💎\nordinary\n"), result = auditWindowsLinkMap(file, forbidden);
    assert.equal(result.sha256, fileHash(file)); assert.equal(result.lines, 2);
  });
  test("global regular expressions cannot skip checks through lastIndex state", t => {
    const file = fixture(t, "ordinary\nforbidden\n"), pattern = /forbidden/g; pattern.lastIndex = 1000;
    assert.throws(() => auditWindowsLinkMap(file, pattern), /forbidden shim/); assert.equal(pattern.lastIndex, 1000);
  });
  test("unbounded individual symbol lines fail with a bounded diagnostic", t => {
    const file = fixture(t, "x".repeat((1 << 20) + 1));
    assert.throws(() => auditWindowsLinkMap(file, forbidden), /symbol line exceeds bounds/);
  });
  test("oversized sparse files fail before reading or allocating their contents", t => {
    const file = fixture(t, ""), fd = fs.openSync(file, "r+"); try { fs.ftruncateSync(fd, (512 << 20) + 1); } finally { fs.closeSync(fd); }
    assert.throws(() => auditWindowsLinkMap(file, forbidden), /bounded regular file/);
  });
  test("empty maps do not masquerade as completed linker evidence", t => {
    assert.throws(() => auditWindowsLinkMap(fixture(t, ""), forbidden), /bounded regular file/);
  });
  test("a complete application requires actual linked adapter symbol tokens", t => {
    const file = fixture(t, " 0001:00000100 clGetPlatformIDs 0000000140001100 OpenCL:icd.obj\n");
    assert.doesNotThrow(() => auditWindowsLinkMap(file, forbidden, [ "clGetPlatformIDs" ]));
    assert.throws(() => auditWindowsLinkMap(file, forbidden, [ "clGetPlatformIDs", "mom_ur_cuda_factory" ]), /omits required adapter symbols: mom_ur_cuda_factory/);
  });
  test("literal text and similarly named private symbols cannot certify an adapter", t => {
    assertThrowsEach(file => auditWindowsLinkMap(file, forbidden, [ "clGetPlatformIDs" ]), [
      " mom_private_clGetPlatformIDs 000001", " ??_C@clGetPlatformIDs@ 000001", " clGetPlatformIDsSuffix 000001",
      "commentary clGetPlatformIDs must not count", " 0001:00000100 mom_private_clGetPlatformIDs 0000000140001100 obj",
    ], /omits required adapter/, line => fixture(t, line));
  });
  test("unbounded, duplicate and source-injecting required symbol lists fail closed", t => {
    const file = fixture(t, "header\n");
    assertThrowsEach(required => auditWindowsLinkMap(file, forbidden, required),
      [[ "" ], [ "a", "a" ], [ "bad\nname" ], [ "x".repeat(4097) ], Array.from({ length: 33 }, (_, i) => "symbol" + i) ], /Invalid required Windows link symbols/);
  });
});

test.describe("Windows standalone map rejects Node runtimes", () => {
  for (const symbol of [ "napi_create_object", "__imp_napi_create_object", "_napi_create_object",
    "?Start@node@@YAXXZ", "?New@Isolate@v8@@SAPEAV12@XZ", "node::Start()", "v8::Isolate::New()" ] ) {
    test("rejects " + symbol, t => {
      const file = fixture(t, " 0001:00000100 " + symbol + " 0000000140001100 runtime:object.obj\n");
      assert.throws(() => auditWindowsLinkMap(file, forbidden), /Node\/V8\/N-API/);
    });
  }
  for (const symbol of [ "?walk@node@graph@sycl@@YAXXZ", "sycl::graph::node::run()", "ordinary_napi_suffix" ]) {
    test("retains unrelated symbol " + symbol, t => {
      assert.doesNotThrow(() => auditWindowsLinkMap(fixture(t, symbol + "\n"), forbidden));
    });
  }
});

const repo_2 = path.resolve(__dirname, ".."), read = (name) => fs.readFileSync(path.join(repo_2, name), "utf8");
const patch = read("runtime/opencl-static-windows.patch");

test.describe("Native Windows OpenCL driver-only boundary", () => {
  test("the reviewed SDK patch has valid unified-diff boundaries", () => {
    const result = spawnSync("git", [ "apply", "--numstat", path.join(repo_2, "runtime/opencl-static-windows.patch") ], { cwd: repo_2, encoding: "utf8", timeout: 5000 });
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stdout.trim().split(/\r?\n/).length, 3);
  });
  for (const [ compiler, language, standard ] of [[ "cc", "c", "c11" ], [ "c++", "c++", "c++17" ]]) {
    test(`real driver path boundary rejects traversal, search paths and unsafe aliases (${language})`, { skip: process.platform !== "linux" }, t => {
      const root = tempDir(t, "mom-windows-opencl-");
      const executable = path.join(root, "probe");
      const built = spawnSync(compiler || "", [ "-x", language || "", "-std=" + standard, "-O2", "-Wall", "-Wextra", "-Werror", "-D_WIN32",
        "-I", path.join(__dirname, "logic/opencl-driver"), "-I", repo_2, path.join(__dirname, "logic/windows-opencl-driver.c"), "-o", executable ], { encoding: "utf8", timeout: 30000 });
      assert.equal(built.status, 0, built.error?.message || built.stderr);
      const result = spawnSync(executable, [], { encoding: "utf8", timeout: 5000 }); assert.equal(result.status, 0, result.stderr);
    });
  }
  test("the ICD cannot enumerate environment-selected application DLLs", () => {
    assert.match(patch, /void khrIcdVendorsEnumerateEnv\(void\)\n \{\n\+#if defined\(MOM_NATIVE_STATIC_OPENCL_WINDOWS\)[\s\S]*?\+ {4}return;\n\+#else/);
    assert.match(patch, /khrIcd_free_getenv\(icdFilenames\);\n {5}}\n\+#endif/);
  });
  test("the original ICD driver load is replaced only in native Windows mode", () => {
    assert.match(patch, /\+#if defined\(MOM_NATIVE_STATIC_OPENCL_WINDOWS\)\n\+ {4}return mom_native_opencl_load_driver\(libraryName\);\n\+#else/);
    assert.match(patch, /return \(void\*\)hTemp;\n\+#endif/);
  });
  for (const name of [ "dxgi.dll", "gdi32.dll" ]) {
    test(`${name} uses OS-only search, never the current directory`, () => {
      const line = patch.split("\n").find(line => line.startsWith("+") && line.includes(JSON.stringify(name)));
      assert.ok(line); assert.match(line, /LoadLibraryExA\(.*NULL, LOAD_LIBRARY_SEARCH_SYSTEM32\)/);
    });
  }
  test("native SDK configuration rejects an unpatched ICD before certifying its archive", () => {
    const cmake = read("tests/native/dpcpp-static/CMakeLists.txt");
    assert.match(cmake, /if\(opencl_env_guard EQUAL -1 OR opencl_driver_guard EQUAL -1\)/);
    assert.match(cmake, /target_compile_definitions\(OpenCL PRIVATE MOM_NATIVE_STATIC_OPENCL_WINDOWS\)/);
    assert.match(cmake, /target_include_directories\(OpenCL PRIVATE "\$\{MOM_SOURCE_REPO\}\/runtime"\)/);
  });
  test("optional ICD plugin layers remain disabled", () => {
    const cmake = read("tests/native/dpcpp-static/CMakeLists.txt");
    for (const name of [ "ENABLE_OPENCL_LAYERS", "ENABLE_OPENCL_LAYERINFO" ]) { assert.match(cmake, new RegExp("set\\(" + name + " OFF CACHE BOOL")); }
  });
  test("Linux cannot opt into the Windows loader exception", { skip: process.platform !== "linux" }, t => {
    const root = tempDir(t, "mom-windows-opencl-platform-");
    const result = spawnSync("cc", [ "-std=c11", "-I", path.join(__dirname, "logic/opencl-driver"), "-I", repo_2,
      "-c", path.join(__dirname, "logic/windows-opencl-driver.c"), "-o", path.join(root, "bad.o") ], { encoding: "utf8", timeout: 30000 });
    assert.notEqual(result.status, 0); assert.match(result.stderr, /Windows-only/);
  });
});

/** Simulate only producer boundaries; these tests never compile or execute a candidate. */
const realHostPlatform = Object.getOwnPropertyDescriptor(process, "platform");
function fixture_3(t) {
  assert.ok(realHostPlatform); Object.defineProperty(process, "platform", { value: "win32", configurable: true });
  t.after(() => Object.defineProperty(process, "platform", realHostPlatform));
  const root = tempDir(t, "mom-windows-source-");
  fs.writeFileSync(path.join(root, "git.exe"), "fixture");
  const configFile = path.join(root, "release.json"), output = path.join(root, "output"), coreFile = path.join(root, "core.json");
  fs.writeFileSync(coreFile, '{"version":1}');
  const profiles = [ "oneapi", "dpcpp-opencl", "dpcpp", "acpp-cuda", "acpp-hip" ], files = Object.fromEntries(profiles.map(profile => {
    const file = path.join(root, profile + ".json"); fs.writeFileSync(file, JSON.stringify({ version: 1, profile,
      ...(profile.startsWith("acpp-") ? { acpp: { git: path.join(root, "git.exe") }} : {}) })); return [ profile,
      file ];
  }));
  const descriptor = { version: 1, windowsSdk: {}, application: { defaultCompiler: "oneapi", tools: {}, sdk: {}}, nativeSources: { core: coreFile, gpu: files }};
  const write = () => fs.writeFileSync(configFile, JSON.stringify(descriptor)); write();
  const steps = [], state = { missingSdk: false, changeAfterCore: false, changeAfterGpu: false, badCore: false, badGpu: false, failController: false, changeGenerated: false, changeDuringPack: false, missingPackingReceipt: false, missingPackingLog: false };
  const tool = path.join(root, "packer"); fs.writeFileSync(tool, "packer");
  const packing = { upx: tool, upxSha256: fileHash(tool) };
  t.mock.method(core, "validateWindowsCoreDescriptor", (value) => value);
  t.mock.method(gpu, "validateWindowsGpuConfig", (value) => value);
  t.mock.method(controller, "validateWindowsControllerConfig", (value) => value);
  t.mock.method(controller, "explicitInputFiles", () => state.missingSdk ? [ path.join(root, "missing-sdk.lib") ] : []);
  t.mock.method(core, "buildNativeWindowsCore", (input, out) => {
    steps.push("core"); assert.equal(input, coreFile); fs.mkdirSync(out); const archive = path.join(out, "cpu-core.lib"); fs.writeFileSync(archive, "core");
    if (state.changeAfterCore) { fs.appendFileSync(files["oneapi"] || "", " "); }
    return { archive: { path: state.badCore ? path.join(out, "wrong.lib") : archive }};
  });
  t.mock.method(gpu, "buildNativeWindowsGpu", (input, out) => {
    const selected = JSON.parse(fs.readFileSync(input, "utf8")), profile = selected.profile; steps.push(profile); fs.mkdirSync(out);
    const record = { profile, factory: state.badGpu ? "mom_native_gpu_wrong" : "mom_native_gpu_" + profile.replaceAll("-", "_") };
    fs.writeFileSync(path.join(out, "result.json"), JSON.stringify(record));
    if (state.changeAfterGpu) { fs.appendFileSync(coreFile, " "); } return record;
  });
  t.mock.method(controller, "buildNativeWindowsController", (input, out) => {
    steps.push("controller"); if (state.failController) { throw new Error("fixture controller failed"); }
    const generated = JSON.parse(fs.readFileSync(input, "utf8")); assert.equal(generated.nativeSources, undefined);
    assert.equal(generated.application.core, path.join(out + ".components", "core", "cpu-core.lib")); assert.equal(generated.application.gpuReceipts.length, 5);
    fs.mkdirSync(out); const file = path.join(out, "mom.exe"); fs.writeFileSync(file, "fixture");
    const artifact = { path: file, bytes: fs.statSync(file).size, sha256: fileHash(file) };
    fs.writeFileSync(path.join(out, "result.json"), JSON.stringify({ version: 1, configHash: fileHash(input), artifact,
      target: generated.target || "x86_64-pc-windows-msvc", buildOnly: true, publicationQualified: false, executed: false }, null, 2) + "\n");
    if (state.changeGenerated) { fs.appendFileSync(input, " "); }
    return { artifact, application: {}, executed: false, buildOnly: true };
  });
  t.mock.method(packer, "packNativeRelease", (options) => {
    steps.push("pack"); fs.mkdirSync(options.output); const file = path.join(options.output, "mom.exe"); fs.copyFileSync(options.source, file);
    if (state.changeDuringPack) { fs.appendFileSync(path.join(path.dirname(options.source) + ".components", "controller.json"), " "); }
    const logs = Object.fromEntries([ "pack", "integrity", "restore" ].map(stage => {
      const file = path.join(options.output, stage + ".log"); fs.writeFileSync(file, "fixture " + stage + "\n", { flag: "wx" });
      return [ stage, { path: file, sha256: fileHash(file) }];
    }));
    const result = { source: { path: options.source, bytes: fs.statSync(options.source).size, sha256: fileHash(options.source) },
      artifact: { path: file, bytes: fs.statSync(file).size, sha256: fileHash(file) }, tool: { path: options.upx, sha256: options.upxSha256 },
      restoredSha256: fileHash(options.source), logs, buildOnly: true, publicationQualified: false };
    if (!state.missingPackingReceipt) { fs.writeFileSync(path.join(options.output, "result.json"), JSON.stringify(result), { flag: "wx" }); }
    if (state.missingPackingLog) { fs.unlinkSync(path.join(options.output, "restore.log")); }
    return result;
  });
  return { root, configFile, output, coreFile, files, descriptor, write, steps, state, run: (pack = false) => buildNativeArtifact(configFile, output, pack ? packing : undefined, {}) };
}

test.describe("Windows native source-build orchestration", () => {
  test("automatic Windows Core production does not start on a Linux cross-build host", { skip: process.platform === "win32" }, t => {
    const f = fixture_3(t); Object.defineProperty(process, "platform", { value: "linux", configurable: true });
    assert.throws(f.run, /requires a Windows build host/); assert.equal(f.steps.length, 0); assert.ok(!fs.existsSync(f.output + ".components"));
  });
  test("existing Core and all original GPU builders run before the shared controller", t => {
    const f = fixture_3(t), result = f.run();
    assert.deepEqual(f.steps, [ "core", "oneapi", "dpcpp-opencl", "acpp-cuda", "dpcpp", "acpp-hip", "controller" ]);
    assert.equal(result.artifact.path, path.join(f.output, "mom.exe")); const receipt = JSON.parse(fs.readFileSync(path.join(f.output, "entrypoint.json"), "utf8"));
    assert.equal(Object.keys(receipt.componentHashes).length, 7); for (const [ file, hash ] of Object.entries(receipt.componentHashes)) { assert.equal(fileHash(file), hash); }
    assert.equal(receipt.generatedDescriptor.sha256, fileHash(receipt.generatedDescriptor.path));
    assert.deepEqual(receipt.producerReceipt, { path: path.join(f.output, "result.json"), sha256: fileHash(path.join(f.output, "result.json")) });
    assert.equal(receipt.componentHashes[receipt.producerReceipt.path], receipt.producerReceipt.sha256);
    assert.equal(receipt.publicationQualified, false);
  });
  test("symlinked output parents cannot redirect component builds into the repository", { skip: process.platform === "win32" }, t => {
    const f = fixture_3(t), link = path.join(f.root, "source-link"); fs.symlinkSync(path.join(__dirname, ".."), link, "dir");
    assert.throws(() => buildNativeArtifact(f.configFile, path.join(link, "native-test")), /outside the repository/); assert.equal(f.steps.length, 0);
  });
  testRows("rejects malformed, incomplete, conflicting, or pre-existing source-build inputs before any compilation", () => [
    [ "missing GPU profile", f => { Reflect.deleteProperty(f.descriptor.nativeSources.gpu, "acpp-hip"); f.write(); }, /every maintained GPU/ ],
    [ "unexpected GPU profile", f => { Object.assign(f.descriptor.nativeSources.gpu, { other: f.coreFile }); f.write(); }, /every maintained GPU/ ],
    [ "prebuilt core", f => { Object.assign(f.descriptor.application, { core: f.coreFile }); f.write(); }, /source-build descriptor/ ],
    [ "wrong GPU profile", f => writeJson(f.files["oneapi"], { version: 1, profile: "other" }), /profile differs/ ],
    [ "relative core", f => { f.descriptor.nativeSources.core = "relative"; f.write(); }, /source-build descriptor/ ],
    [ "missing SDK", f => { f.state.missingSdk = true; }, /static SDK input/ ],
    [ "missing acpp git field", f => editJson(f.files["acpp-hip"], c => { delete c.acpp.git; }), /explicit absolute Git/ ],
    [ "missing git binary", f => fs.unlinkSync(path.join(f.root, "git.exe")), /Missing Windows AdaptiveCpp Git/ ],
    [ "existing workspace", f => fs.mkdirSync(f.output + ".components"), /workspace/ ],
  ], ([ label, mutate, pattern ], t) => {
    const f = fixture_3(t); mutate(f);
    assert.throws(f.run, pattern, label);
    assert.equal(f.steps.length, 0, label);
    if (label === "missing GPU profile") { assert.ok(!fs.existsSync(f.output + ".components")); }
  });
  testRows("stops on mid-build drift, unexpected producer outputs, controller errors, and packing-time drift", () => [
    [ "changeAfterCore", "changeAfterCore", false, /source descriptor changed/, f => assert.deepEqual(f.steps, [ "core" ]) ],
    [ "changeAfterGpu", "changeAfterGpu", false, /source descriptor changed/, f => assert.deepEqual(f.steps, [ "core", "oneapi" ]) ],
    [ "badCore", "badCore", false, /unexpected archive/, f => assert.deepEqual(f.steps, [ "core" ]) ],
    [ "badGpu", "badGpu", false, /unexpected graph/, f => assert.deepEqual(f.steps, [ "core", "oneapi" ]) ],
    [ "failController", "failController", false, /controller failed/, f => assert.ok(!fs.existsSync(path.join(f.output, "entrypoint.json"))) ],
    [ "changeGenerated", "changeGenerated", true, /descriptor changed during compilation/, f => assert.ok(!f.steps.includes("pack")) ],
    [ "changeDuringPack", "changeDuringPack", true, /descriptor changed during packing/, f => assert.ok(!fs.existsSync(path.join(f.output, "entrypoint.json"))) ],
  ], ([ label, flag, pack, pattern, check ], t) => {
    const f = fixture_3(t); f.state[flag] = true;
    assert.throws(() => f.run(pack), pattern, label);
    check(f);
  });
});

test.describe("Windows source-build packing evidence", () => {
  test("packed builds bind fresh components and the complete packing receipt", t => {
    const f = fixture_3(t), result = f.run(true), receipt = readJson(path.join(f.output, "entrypoint.json"));
    assert.equal(f.steps.at(-1), "pack"); assert.equal(result.artifact.path, path.join(f.output, "mom.exe"));
    assert.equal(receipt.generatedDescriptor.path, path.join(f.output + ".unpacked.components", "controller.json"));
    assert.equal(receipt.generatedDescriptor.sha256, fileHash(receipt.generatedDescriptor.path));
    assert.equal(receipt.producerReceipt.path, path.join(f.output + ".unpacked", "result.json"));
    assert.equal(receipt.componentHashes[receipt.producerReceipt.path], receipt.producerReceipt.sha256);
    assert.equal(receipt.packingReceipt.path, path.join(f.output, "result.json"));
    assert.equal(receipt.packingReceipt.sha256, fileHash(receipt.packingReceipt.path));
  });
  for (const flag of [ "missingPackingReceipt", "missingPackingLog" ]) {
    test(`rejects ${flag} without a release entrypoint`, t => {
      const f = fixture_3(t); f.state[flag] = true;
      assert.throws(() => f.run(true), /packer did not write a regular result receipt|packing log is missing or changed/);
      assert.ok(!fs.existsSync(path.join(f.output, "entrypoint.json")));
    });
  }
});

test.describe("Windows original adapter namespace boundary", () => {
  test("CRT aliases retain their external override and weak fallback definitions", () => {
    const definitions = new Set([ "weakCRT", "private" ]), names = coffExternalFallbacks(definitions, [[ "externalCRT", "weakCRT" ]]);
    assert.deepEqual([ ...names ].sort(), [ "externalCRT", "weakCRT" ]); assert.equal(names.has("private"), false);
  });
  for (const [ name, defined, aliases, expected ] of [
    [ "an externally visible alias chain is preserved until its defined fallback",
      [ "leaf" ], [[ "outer", "inner" ], [ "inner", "leaf" ]], [ "inner", "leaf", "outer" ]],
    [ "private defined aliases do not become external fallback roots",
      [ "private", "other" ], [[ "private", "other" ]], []],
    [ "alias cycles terminate without losing external names",
      [], [[ "left", "right" ], [ "right", "left" ]], [ "left", "right" ]],
  ]) {
    test(name, () => assert.deepEqual([ ...coffExternalFallbacks(new Set(defined), aliases) ].sort(), expected));
  }
  test("contradictory CRT aliases cannot be silently overwritten", () => {
    assert.throws(() => coffExternalFallbacks(new Set(), [[ "external", "one" ], [ "external", "two" ]]),
      /Conflicting/);
    assert.deepEqual([ ...coffExternalFallbacks(new Set(), [[ "external", "one" ], [ "external", "one" ]]) ].sort(), [ "external", "one" ]);
  });
  test("fallback metadata shares the existing bounded symbol budget", () => {
    assert.throws(() => coffExternalFallbacks(new Set(), [[ "external", "one" ]], 0), /metadata budget/);
    assertThrowsEach(limit => coffExternalFallbacks(new Set(), [], limit), [ -1, NaN, Infinity, 0.5 ], /fallback budget/);
  });
  test("real archive headings are ignored but symbol identities are exact", () => {
    const names = adapterDefinitions("\nfactory.cpp.obj:\nmom_ur_cuda_factory T 0 0\n?urSymbol@@ T 20 0\n__real_data D 0 4\n");
    assert.deepEqual([ ...names ], [ "mom_ur_cuda_factory", "?urSymbol@@", "__real_data" ]);
  });
  test("malformed or excessive definition metadata fails closed", () => {
    assertThrowsEach(adapterDefinitions, [ "not a symbol", "A".repeat(4097) + " T 0 0", "one T not-hex" ], /Malformed/);
    assert.throws(() => adapterDefinitions(" ".repeat((16 << 20) + 1)), /exceeds bounds/);
  });
  testRejections("adapter inputs must be absolute before opening an SDK receipt",
    row => adapterSdkInputs(...row), [
      [ "relative", "/descriptor", "/cuda" ], [ "/sdk", "relative", "/cuda" ], [ "/sdk", "/descriptor", "/cuda\n" ],
    ], /absolute SDK/);
  testThrows("preparation cannot execute tools without build-only admission",
    () => prepareWindowsAdapters("/absent", "/absent", "/absent", "/absent", {}), /MOM_AOT_BUILD_ONLY/);
  test("direct calls and Windows import pointers select the same exact driver APIs", () => {
    assert.deepEqual(windowsDriverRequirements("cuInit U 0 0\n__imp_nvmlInit_v2 U 0 0\n__imp_nvmlErrorString U 0 0\n__imp_nvmlInit_v2 U 0 0\n__imp_other U 0 0\n__imp_nvmlUnused T 0 4\n"),
      { names: [ "cuInit", "nvmlErrorString", "nvmlInit_v2" ], pointers: [ "nvmlErrorString", "nvmlInit_v2" ]});
  });
  test("only actual import pointers acquire a typed alias, without an NVML application DLL", () => {
    const source = windowsDriverBindings([ "cuInit", "nvmlInit_v2" ], "cuda");
    assertIncludes(source, [ "WindowsCudaCall<decltype(&::nvmlInit_v2)>::template call<mom_cuda_name_1>",
      "decltype(&::cuInit) __imp_cuInit", 'asm("mom_cuda_thunk_1")' ]);
    assert.doesNotMatch(source, /LoadLibrary|nvml\.dll|ast-dump|Signature</);
  });
  testRejections("unknown, duplicate and malformed import-pointer aliases fail before compilation",
    names => windowsDriverBindings(names, "cuda"),
    [[], [ "wrong" ], [ "cuInit", "cuInit" ], [ "cuInit;bad" ]], /Invalid Windows driver/);
  test("generated driver labels compile and link direct/import calls without C++ ABI-name parsing", t => {
    const suffix = process.platform === "win32" ? ".exe" : "", bin = process.env["MOM_TEST_LLVM_BIN"];
    const tools = [ "clang-cl", "llvm-nm", "lld-link" ].map(name => {
      if (bin) { return path.join(bin, name + suffix); }
      const found = spawnSync(process.platform === "win32" ? "where.exe" : "which", [ name ], { encoding: "utf8", timeout: 5000 });
      return found.status === 0 ? found.stdout.trim().split(/\r?\n/)[0] : undefined;
    });
    if (tools.some(file => !file || !fs.statSync(file, { throwIfNoEntry: false })?.isFile())) { t.skip("COFF LLVM tools unavailable; set MOM_TEST_LLVM_BIN"); return; }
    const [ clang, nm, linker ] = tools, root = tempDir(t, "mom-driver-labels-");
    const run = (command, args) => {
      assert.ok(command);
      return expectRun(command, args, { cwd: root, timeout: 30000, maxBuffer: 4 << 20 }).stdout;
    };
    const compile = (name, source) => {
      const file = writeFile(path.join(root, name + ".cpp"), source), object = path.join(root, name + ".obj");
      run(clang, [ "--target=x86_64-pc-windows-msvc", "/nologo", "/std:c++17", "/O2", "/GS-", "/c",
        "-I" + root, file, "/Fo" + object ]);
      return object;
    };
    const objects = [], aliases = [], declarations = [], comparisons = [];
    fs.mkdirSync(path.join(root, "runtime"));
    for (const kind of [ "hip", "cuda" ]) {
      const names = kind === "hip" ? [ "hipGetDeviceCount", "hipGetErrorString", "hipCopyPayload" ] : [ "cuInit", "nvmlErrorString" ];
      fs.copyFileSync(path.join(__dirname, "logic/windows-driver-bindings.h"), path.join(root, "runtime/windows-" + kind + "-driver.h"));
      const object = compile(kind, windowsDriverBindings(names, kind));
      aliases.push(...windowsTypedDriverAliases_1(run(nm, [ "-P", "--defined-only", object ]), names, kind));
      objects.push(object);
      declarations.push(...names.map(name => `extern "C" decltype(&::${name}) __imp_${name};`));
      comparisons.push(...names.map(name => `&::${name} == __imp_${name}`));
    }
    const callerObject = compile("caller", [ '#include "runtime/windows-hip-driver.h"', ...declarations,
      'extern "C" __declspec(dllexport) bool binding_probe() { return ' + comparisons.join(" && ") + "; }" ].join("\n"));
    run(linker, [ "/dll", "/noentry", "/nodefaultlib", "/out:" + path.join(root, "bindings.dll"), ...objects, callerObject, ...aliases ]);
  });
  for (const [ mode, name ] of [[ 0, "available driver" ], [ 1, "absent drivers" ],
    [ 2, "missing optional exports" ]]) {
    test(`real Windows CUDA/NVML template: ${name}, typed ABI and cached lookup`, { skip: process.platform !== "linux" }, t => {
      const executable = path.join(tempDir(t, "mom-windows-cuda-"), "probe");
      expectRun("c++", [ "-std=c++17", "-O2", ...cppWarnings, "-D_WIN32", "-I", path.join(__dirname, "logic/cuda-driver"),
        "-I", repo_1, path.join(__dirname, "logic/windows-cuda-driver.cpp"), "-o", executable ], { timeout: 30000 });
      expectRun(executable, [ String(mode) ], { timeout: 5000, stdout: /ABI, fallback and cached lifetime passed/ });
    });
  }
});

/** Shape-only inputs: the producer verifies original source/archive hashes before selection. */
function linksFixture() {
  return { artifacts: [ "mom-sycl-static", "ur_loader", "ur_common", "ur_adapter_cuda", "ur_adapter_level_zero", "ur_adapter_level_zero_v2", "ur_adapter_opencl",
    "ze_loader", "level_zero_utils", "umf", "umf_ba", "umf_coarse", "umf_utils", "hwloc", "OpenCL" ].map(name => ({ path: path.resolve("/sdk", name + ".lib") })),
  adapters: [ "cuda", "level-zero-v2" ].map(kind => ({ kind, factory: "mom_ur_" + kind.replaceAll("-", "_") + "_factory", archive: path.resolve("/isolated", kind + ".lib") })),
  objects: [ "drivers", "driver-aliases" ].map(name => ({ path: path.resolve("/isolated", name + ".obj") })) };
}

const runtimeLinks = (f = linksFixture()) => windowsRuntimeLinks(f.artifacts, f.adapters, f.objects);

test.describe("Source-built Windows runtime link selection", () => {
  test("includes every original archive exactly once, replacing only isolated adapters", () => {
    const f = linksFixture(), link = runtimeLinks(f);
    assert.equal(link.libraries.length, 13); assert.equal(link.wholeArchives.length, 2);
    assert.equal(windowsDpcppLinks(link, false), link);
    const all = [ ...link.libraries, ...link.wholeArchives ]; assert.equal(new Set(all).size, 15);
    assertRows(f.artifacts, (row) =>
      assert.equal(all.includes(row.path), !/ur_adapter_(?:cuda|level_zero_v2)\.lib$/.test(row.path), row.path));
    for (const row of f.adapters) { assert.ok(all.includes(row.archive)); }
  });
  test("constructor-bearing archives retain whole-archive semantics", () => {
    assert.deepEqual(runtimeLinks().wholeArchives, [ path.resolve("/sdk/mom-sycl-static.lib"), path.resolve("/sdk/ze_loader.lib") ]);
  });
  test("both NVIDIA binding and alias objects are explicit, never archive-only inputs", () => {
    assert.deepEqual(runtimeLinks().objects, [ path.resolve("/isolated/drivers.obj"), path.resolve("/isolated/driver-aliases.obj") ]);
  });
  test("selection does not mutate the verified input cohort", () => {
    const f = linksFixture(), original = JSON.stringify(f);
    runtimeLinks(f);
    assert.equal(JSON.stringify(f), original);
  });
  testRows("rejects partial, duplicate, mismatched, aliased, unisolated, or missing-constructor cohorts", () => [
    [ "partial", f => f.artifacts.pop(), /Incomplete Windows runtime/ ],
    [ "extra archive", f => f.artifacts.push({ path: path.resolve("/sdk/compiler.lib") }), /Incomplete Windows runtime/ ],
    [ "reordered SDK", f => f.artifacts.reverse(), /ordered Windows runtime/ ],
    [ "substituted transitive dependency", f => { f.artifacts.at(-1).path = path.resolve("/sdk/other.lib"); }, /ordered Windows runtime/ ],
    [ "reordered adapters", f => f.adapters.reverse(), /Incomplete isolated/ ],
    [ "reordered objects", f => f.objects.reverse(), /ordered Windows runtime/ ],
    [ "duplicate basename", f => { f.artifacts[0] = { path: path.resolve("/other/ur_loader.lib") }; }, /Duplicate Windows runtime/ ],
    [ "repeated adapter", f => { f.adapters[1] = { ...f.adapters[0] }; }, /Incomplete isolated/ ],
    [ "wrong factory", f => { f.adapters[0].factory = "mom_ur_wrong_factory"; }, /Incomplete isolated.*cuda/ ],
    [ "unisolated archive", f => { f.adapters[0].archive = path.resolve("/sdk/ur_adapter_cuda.lib"); }, /Incomplete isolated.*cuda/ ],
    [ "aliased adapters", f => { f.adapters[1].archive = f.adapters[0].archive; }, /Incomplete isolated.*level-zero-v2/ ],
    [ "missing constructor archive", f => { f.artifacts[0] = { path: path.resolve("/sdk/unexpected.lib") }; }, /Missing constructor-bearing/ ],
  ], ([ label, mutate, pattern ]) => {
    const f = linksFixture(); mutate(f);
    assert.throws(() => runtimeLinks(f), pattern, label);
  });
  test("missing, duplicate and non-object driver bindings fail closed", () => {
    const one = { path: path.resolve("/one.obj") };
    assertThrowsEach(objects => runtimeLinks({ ...linksFixture(), objects }),
      [[ one ], [ one, one ], [ one, { path: path.resolve("/two.lib") }]], /Incomplete Windows runtime|Duplicate Windows runtime/);
  });
  test("relative paths, newline injection and shared-library spellings are not accepted", () => {
    for (const file of [ "relative.lib", path.resolve("/bad\nname.lib"), path.resolve("/bad\0name.lib"), path.resolve("/bad.dll") ]) {
      const f = linksFixture();
      f.artifacts[0] = { path: file };
      assert.throws(() => runtimeLinks(f), /Incomplete Windows runtime/);
    }
  });
  test("isolated adapters require distinct absolute static archives", () => {
    for (const archive of [ path.resolve("/sdk/ur_loader.lib"), "relative.lib", path.resolve("/bad\nname.lib"), path.resolve("/isolated/cuda.dll") ]) {
      const f = linksFixture();
      f.adapters[0].archive = archive;
      assert.throws(() => runtimeLinks(f), /Incomplete isolated.*cuda/);
    }
  });
});

// Only the external tool calls are simulated. Exercise the real response writer, PE
// inspection, recipe selection, original receipt admission and export on tiny inputs.
function probeRunner(config, root, dll = "KERNEL32.dll") {
  return (command, args, label) => {
    const name = label.split("-")[0], executable = path.join(root, name === "binding" ? "driver-binding.exe" : "runtime.exe");
    if (label.endsWith("-link")) {
      assert.equal(command, config.tools.lldLink);
      assert.deepEqual(args, [ "@" + path.join(root, name + "-link.rsp") ]);
      writeFile(executable, name + " PE fixture");
    } else {
      assert.equal(command, config.tools.llvmReadobj);
      assert.deepEqual(args, [ "--file-headers", "--coff-imports", executable ]);
      writeFile(path.join(root, label + ".log"), [
        "Format: COFF-x86-64", "Magic: 0x20B", "DelayImportDescriptorRVA: 0x0", "DelayImportDescriptorSize: 0x0",
        "Import {", "  Name: " + dll, "}", "",
      ].join("\n"));
    }
    return "";
  };
}

test("combined probe links exactly the runtime selection and fails on unresolved inputs or unapproved imports", { skip: process.platform !== "linux" }, t => {
  const root = tempDir(t, "mom-win-probes-"), config = windowsControllerConfig(root), link = runtimeLinks();
  const admitted = windowsBindingProbe(config, root, link, true, probeRunner(config, root));
  assert.deepEqual(admitted.proof.imports, [ "kernel32.dll" ]);
  assert.equal(admitted.proof.executed, false);
  const args = fs.readFileSync(path.join(root, "runtime-link.rsp"), "utf8").trim().split("\r\n").map(row => JSON.parse(row));
  assert.deepEqual(args.filter(arg => arg.startsWith("/isolated/") || arg.startsWith("/sdk/") || arg.startsWith("/wholearchive:")),
    [ ...link.objects, ...link.wholeArchives.map(file => "/wholearchive:" + file), ...link.libraries ]);
  assert.deepEqual(windowsBindingProbe(config, root, link, true), admitted);
  assert.throws(() => windowsBindingProbe(config, root, { ...link, libraries: link.libraries.slice(0, -1) }, true), /link response is stale/);
  const broken = mkdir(path.join(root, "broken")), bad = mkdir(path.join(root, "bad"));
  assert.throws(() => windowsBindingProbe(config, broken, link, true, (command, args) => {
    assert.equal(command, config.tools.lldLink);
    assert.match(fs.readFileSync(args[0].slice(1), "utf8"), /OpenCL\.lib/);
    throw new Error("unresolved clGetPlatformIDs");
  }), /unresolved clGetPlatformIDs/);
  assert.throws(() => windowsBindingProbe(config, bad, link, true, probeRunner(config, bad, "unexpected.dll")), /unapproved DLL/);
  fs.appendFileSync(path.join(root, "runtime-imports.log"), "Import {\n  Name: unexpected.bin\n}\n");
  assert.throws(() => windowsBindingProbe(config, root, link, true), /Malformed Windows binding import/);
});

function sdkFixture(t) {
  const root = tempDir(t, "mom-win-original-"), sdkRoot = path.join(root, "sdk"), cuda = path.join(root, "cuda"),
    dpcppRoot = path.join(root, "dpcpp"), config = windowsControllerConfig(path.join(root, "tools")),
    descriptorFile = writeJson(path.join(root, "descriptor.json"), config), prepared = {}, roots = {},
    patches = new Set(), sourceRoot = path.join(root, "sources");
  writeFile(path.join(sourceRoot, "umf/cmake/fix_coverity_issues.patch"));
  for (const [ name, component ] of Object.entries(sdkComponents("windows"))) {
    const directory = mkdir(path.join(sourceRoot, name)), selected = component.patches.map(file => "runtime/" + file);
    for (const file of selected) { patches.add(file); }
    const inputs = selected.map(file => path.join(repo_1, file));
    if (name === "hwloc") { inputs.push(path.join(sourceRoot, "umf/cmake/fix_coverity_issues.patch")); }
    roots[name] = directory;
    prepared[name] = { ...component, root: directory, patches: fileHashes(inputs), files: sdkSourceFiles(directory) };
  }
  const sourcesFile = writeJson(path.join(sourceRoot, "sources.json"), { version: 2, target: "windows", status: "PASS",
    compiled: false, buildOnly: true, publicationQualified: false, prepared,
    recipe: sourceInputs(repo_1, [], [ "scripts/prepare-native-sdk-sources.js", "scripts/native-dpcpp-pins.js",
      "scripts/build-source-inputs.js", "scripts/build-environment.js", ...patches ]) });
  const plan = windowsStaticSdkPlan(roots, config, dpcppRoot, cuda, sdkRoot, 2);
  writeJson(config.windowsSdk.overlay, { roots: []});
  for (const directory of config.windowsSdk.libraryRoots) { mkdir(directory); }
  for (const name of [ "kernel32", "user32", "gdi32", "winspool", "shell32", "ole32", "oleaut32", "uuid",
    "comdlg32", "advapi32", "dbghelp", "cfgmgr32", "runtimeobject" ]) { writeArchive(path.join(config.windowsSdk.libraryRoots[2], name + ".lib")); }
  const { files, headerRoots } = windowsStaticSdkFiles(plan, sourcesFile, descriptorFile, dpcppRoot, cuda);
  for (const file of [ ...files, config.tools.llvmNm, ...[ "llvm-ar", "llvm-objcopy" ].map(name => path.join(root, "tools", name)) ]) {
    if (!fs.existsSync(file)) { writeFile(file); }
  }
  const headers = headerRoots.map(root => {
    writeFile(path.join(root, "fixture.h"));
    return { root, files: sdkSourceFiles(root) };
  });
  const fingerprints = fileHashes([ ...files, writeFile(path.join(sdkRoot, "toolchain.cmake"), plan.toolchain),
      writeFile(plan.ruleOverride, plan.ruleOverrideText) ]), recipe = windowsStaticSdkRecipe();
  writeJson(path.join(sdkRoot, "before.json"), { sourcesFile, recipe, fingerprints, headers, configure: plan.configure, compile: plan.compile }, true);
  const artifacts = plan.artifacts.map(name => {
    const file = writeArchive(path.join(plan.build, name), name);
    return { path: file, sha256: fileHash(file), bytes: fs.statSync(file).size };
  });
  const binding = writeFile(path.join(plan.build, "native-opencl-binding-static.exe"));
  const sdk = { version: 1, sourcesFile, fingerprints, headers, recipe, hostCompilerVersion: "clang fixture", artifacts,
    binding: { path: binding, sha256: fileHash(binding), imports: [ "kernel32.dll" ]},
    buildOnly: true, executed: false, publicationQualified: false, scope: "fixture" };
  const sdkFile = writeJson(path.join(sdkRoot, "result.json"), sdk), compiler = path.join(dpcppRoot, "bin/clang++"),
    expected = { sdkFile, sdkSha256: fileHash(sdkFile), descriptorFile, descriptorSha256: fileHash(descriptorFile),
      sourcesFile, sourcesSha256: fileHash(sourcesFile), dpcppRoot, compilerSha256: fileHash(compiler) };
  return { root, expected, config, sdk, compiler, cuda };
}

// Always start from the original receipt. A failed write must never satisfy the expected reader failure.
function rejectChanges(file, original, read, cases, commonPattern) {
  assertThrowsEach(read, cases, commonPattern, change => {
    const altered = structuredClone(original);
    change(altered);
    writeJson(file, altered);
  });
  writeJson(file, original);
}

test("SDK admission rejects repinned alternate paths, missing compiler or tools, and reordered headers and artifacts", { skip: process.platform !== "linux" }, t => {
  const { root, expected, config, sdk, compiler, cuda } = sdkFixture(t), { sdkFile, descriptorFile } = expected;
  const admit = pins => adapterSdkInputs(sdkFile, descriptorFile, cuda, pins);
  assert.ok(admit(expected).inputs[config.tools.lldLink]);
  assertThrowsEach(key => admit({ ...expected, [key]: "0".repeat(64) }),
    [ "sdkSha256", "descriptorSha256", "sourcesSha256", "compilerSha256" ], /stale original/);
  const read = () => admit({ ...expected, sdkSha256: fileHash(sdkFile) });
  rejectChanges(sdkFile, sdk, read, [
    r => { r.sourcesFile = writeFile(path.join(root, "other-sources.json"), fs.readFileSync(expected.sourcesFile)); r.fingerprints[r.sourcesFile] = expected.sourcesSha256; },
    r => { delete r.fingerprints[compiler]; },
    r => { delete r.fingerprints[config.tools.lldLink]; },
    r => { r.fingerprints[writeFile(path.join(root, "other/bin/clang++"))] = expected.compilerSha256; },
    r => { r.headers[0].root = r.headers[1].root; },
    r => { r.headers.reverse(); },
    r => { r.artifacts.reverse(); },
    r => { r.artifacts[0].extra = 1; },
    r => { r.binding.imports = [ "unexpected.dll" ]; },
  ], /stale original|archive changed|binding proof/);
  fs.appendFileSync(compiler, "changed");
  assert.throws(() => admit(expected), /SDK input changed/);
});

test("real adapter reader and export bind the SDK, ordered payloads, isolation, tools and combined probe", { skip: process.platform !== "linux" }, t => {
  const { root, expected, config, sdk, cuda } = sdkFixture(t), { sdkFile, descriptorFile } = expected,
    output = mkdir(path.join(root, "adapters")), env = { MOM_AOT_BUILD_ONLY: "1" },
    { inputs, tools } = adapterSdkInputs(sdkFile, descriptorFile, cuda, expected),
    sourceHashes = fileHashes([ "native-compiler-isolation", "build-source-inputs" ].map(name => require.resolve("../scripts/" + name))),
    toolHashes = fileHashes(Object.values(tools)), build = { version: 1, buildOnly: true, executed: false, publicationQualified: false };
  const adapters = [ "cuda", "level-zero-v2" ].map(kind => {
    const directory = path.join(output, kind + "-isolated"), prefix = "mom_ur_" + kind.replaceAll("-", "_"),
      factory = prefix + "_factory", input = writeArchive(path.join(output, kind + ".lib")),
      archive = writeArchive(path.join(directory, kind + ".lib"), kind), sha256 = fileHash(archive),
      map = writeFile(path.join(directory, "rename.map")),
      isolation = writeJson(path.join(directory, "result.json"), { ...build, prefix: prefix + "_private_", entryPoints: [ factory ],
        map, mapSha256: fileHash(map), toolHashes, sourceHashes, symbols: 100,
        transformed: [{ input, inputSha256: fileHash(input), output: archive, sha256, members: 1, rewrittenMembers: 0, checkedMemberSha256: fileHash(input) }],
        checks: { memberOrderPreserved: true, nonDirectivePayloadsPreserved: true, mappedDirectivesPreserved: true,
          symbolOrderPreserved: true, auxiliaryRecordsPreserved: true, relocationsPreserved: true }});
    return { kind, factory, isolation, isolationSha256: fileHash(isolation), archive, sha256 };
  });
  const objects = [ "drivers.obj", "driver-aliases.obj" ].map(name => {
    const file = writeFile(path.join(output, name), coffObject());
    return { path: file, sha256: fileHash(file) };
  });
  const names = [ "cuInit", "nvmlErrorString", ...Array.from({ length: 18 }, (_, i) => "cuInput" + i) ].sort(),
    symbols = names.map((_, i) => "mom_cuda_thunk_" + i + " T 0 0").join("\n"),
    driver = { objects, names, pointers: [], aliases: windowsTypedDriverAliases_1(symbols, names, "cuda") };
  writeFile(path.join(output, "driver-imports.log"), names.map(name => name + " U 0 0").join("\n"));
  writeFile(path.join(output, "driver-symbols.log"), symbols);
  const header = path.join(expected.dpcppRoot, "include/fixture.h");
  for (const name of [ "cuda-factory", "level-zero-v2-factory", "drivers", "driver-aliases", "binding", "runtime" ]) {
    writeFile(path.join(output, name + ".d"), 'out.obj: "' + header + '"\n');
  }
  const link = windowsRuntimeLinks(sdk.artifacts, adapters, driver.objects),
    probe = runtime => windowsBindingProbe(config, output, link, runtime, probeRunner(config, output)).proof,
    receipt = { ...build, sdkFile, descriptorFile, inputs, recipe: windowsAdapterRecipe(), adapters, headers: fileHashes([ header ]),
      driver, link, binding: probe(false), runtimeBinding: probe(true), scope: "fixture" },
    producer = writeJson(path.join(output, "result.json"), receipt),
    read = () => windowsDpcppProducerInputs(producer, cuda, env, expected);
  const installed = exportWindowsDpcppComponent(producer, cuda, path.join(root, "component"), env, expected);
  assert.deepEqual(installed.link.libraries.map(file => path.basename(file)), link.libraries.map(file => path.basename(file)));
  assert.equal(Object.keys(installed.files).length, 18);
  rejectChanges(producer, receipt, read, [
    [ r => { r.sdkFile = writeFile(path.join(root, "other/result.json"), fs.readFileSync(sdkFile)); r.inputs[r.sdkFile] = expected.sdkSha256; }, /selected SDK/ ],
    [ r => { r.descriptorFile = writeFile(path.join(root, "other/descriptor.json"), fs.readFileSync(descriptorFile)); }, /selected SDK/ ],
    [ r => { delete r.inputs[config.tools.lldLink]; }, /producer inputs/ ],
    [ r => { r.inputs[header] = fileHash(header); }, /producer inputs/ ],
    [ r => { delete r.headers[header]; }, /adapter producer receipt/ ],
    [ r => { r.headers[header] = "0".repeat(64); }, /producer inputs/ ],
    [ r => { r.link.libraries.reverse(); }, /link selection/ ],
    [ r => { r.adapters.reverse(); }, /isolated Windows adapter/ ],
    [ r => { r.adapters[0].isolationSha256 = "0".repeat(64); }, /isolation preservation/ ],
    [ r => { r.adapters[0].archive = writeArchive(path.join(root, "other/cuda.lib"), "cuda"); r.link.libraries[2] = r.adapters[0].archive; }, /adapter producer paths/ ],
    [ r => { r.driver.objects[0].path = writeFile(path.join(root, "other/drivers.obj"), coffObject()); r.link.objects[0] = r.driver.objects[0].path; }, /producer inputs/ ],
    [ r => { r.driver.aliases.reverse(); }, /driver binding inputs/ ],
    [ r => { delete r.runtimeBinding; }, /adapter producer receipt/ ],
    [ r => { r.runtimeBinding.executed = true; }, /binding proof/ ],
    [ r => { r.runtimeBinding.imports = [ "ws2_32.dll" ]; }, /binding proof/ ],
    [ r => { r.runtimeBinding.imports.push("unexpected.dll"); }, /binding proof/ ],
    [ r => { r.runtimeBinding = r.binding; }, /binding proof/ ],
  ]);
  fs.appendFileSync(receipt.runtimeBinding.path, "changed");
  assert.throws(read, /binding proof/);
});

const emptySdk = { libraries: [], wholeArchives: [], objects: []};

function controller_1(root, sdk) {
  const config = windowsControllerConfig(root), tool = path.join(root, "tool.exe");
  config.windowsSdk.libraryRoots = [ root ];
  config.application = { core: path.join(root, "cpu-core.lib"), gpuReceipts: [], defaultCompiler: "oneapi",
    tools: { llvmAr: tool, llvmObjcopy: tool }, sdk };
  return config;
}

function originalState(f) {
  return { links: f.links, producer: { path: "/original/receipt.json", sha256: "1".repeat(64) }, files: fileHashes(Object.values(f.links).flat()) };
}

const componentTest = fixtureTests({}, fixture_1);

test.describe("Windows static runtime component boundary", () => {
  componentTest("retains complete producer order, required features, and constructor/object roots", f => {
    const producer = { path: "/p", sha256: "1".repeat(64) };
    assert.equal(windowsDpcppLinks(f.links, false), f.links);
    assert.equal(f.links.libraries.length, 13);
    for (const name of required) {
      // Keep the length valid so each missing runtime feature reaches the membership check.
      const libraries = f.links.libraries.map(file =>
        path.basename(file) === name + ".lib" ? path.join(f.input, "unexpected.lib") : file);
      const links = { ...f.links, libraries };
      assert.throws(() => stageWindowsDpcppComponent(links, producer, f.output), /membership/, name);
      assert.equal(fs.existsSync(f.output), false);
    }
    for (const [ mutate, pattern ] of [
      [ links => { links.libraries.pop(); }, /Incomplete/ ],
      [ links => { links.libraries.push(path.join(f.input, "compiler.lib")); }, /Incomplete/ ],
      [ links => { links.libraries.push(links.wholeArchives.pop()); }, /Incomplete/ ],
      [ links => { links.objects.pop(); }, /Incomplete/ ],
      [ links => { links.libraries[0] = path.join(f.input, "CUDA.lib"); }, /membership/ ],
      [ links => { links.libraries.reverse(); }, /membership/ ],
      [ links => { links.wholeArchives.reverse(); }, /membership/ ],
      [ links => { links.objects.reverse(); }, /membership/ ],
    ]) {
      const links = structuredClone(f.links);
      mutate(links);
      assert.throws(() => stageWindowsDpcppComponent(links, producer, f.output), pattern);
      assert.equal(fs.existsSync(f.output), false);
    }
    const objBytes = fs.readFileSync(f.links.objects[0]);
    fs.writeFileSync(f.links.objects[0], "not COFF");
    assert.throws(() => f.produce(), /COFF/);
    assert.equal(fs.existsSync(f.output), false);
    fs.writeFileSync(f.links.objects[0], objBytes);

    const r = f.produce();
    assert.deepEqual(r.link.libraries.map(n => path.basename(n)), f.links.libraries.map(n => path.basename(n)));
    assert.deepEqual(r.link.wholeArchives.map(n => path.basename(n)), [ "mom-sycl-static.lib", "ze_loader.lib" ]);
    assert.deepEqual(r.link.objects.map(n => path.basename(n)), [ "drivers.obj", "driver-aliases.obj" ]);

    const relative = { libraries: f.links.libraries.map(n => "lib/" + path.basename(n)),
      wholeArchives: [ "lib/mom-sycl-static.lib", "lib/ze_loader.lib" ],
      objects: [ "objects/drivers.obj", "objects/driver-aliases.obj" ]};
    assert.equal(windowsDpcppLinks(relative, true), relative);
    const first = path.basename(relative.libraries[0]), rest = relative.libraries.slice(1);
    assertThrowsEach(name => windowsDpcppLinks({ ...relative, libraries: [ name, ...rest ]}, true),
      [ "lib/../" + first, "/" + first, "lib/evil\\" + first, "lib/" + first + "\n", "lib/payload.dll" ], /membership/);
    assertThrowsEach(links => windowsDpcppLinks(links, false),
      [{ ...f.links, injected: true }, { ...f.links, libraries: Array(513).fill("/lib.lib") }], /Incomplete/);
    assert.throws(() => exportWindowsDpcppComponent("/absent", "/cuda", "/output", {}), /MOM_AOT_BUILD_ONLY/);
  });

  componentTest("warm matching preserves producer, payload order, and hashes against repinned or post-admission drift", f => {
    const original = originalState(f);
    f.produce();
    const manifest = path.join(f.output, "component.json"), before = fs.readFileSync(manifest);
    assert.deepEqual(matchWindowsDpcppComponent(f.output, original), windowsDpcppComponentInputs(f.output));
    assert.deepEqual(fs.readFileSync(manifest), before);
    assert.throws(() => matchWindowsDpcppComponent(f.output, { ...original, producer: { ...original.producer, sha256: "2".repeat(64) }}), /another original producer/);
    assert.throws(() => matchWindowsDpcppComponent(f.output, { ...original, links: { ...f.links, libraries: [ ...f.links.libraries ].reverse() }}), /ordered payloads/);

    const changed = path.join(f.output, "lib/ur_loader.lib");
    fs.appendFileSync(changed, "changed");
    f.edit(v => { v.files["lib/ur_loader.lib"] = fileHash(changed); });
    assert.ok(windowsDpcppComponentInputs(f.output));
    assert.throws(() => matchWindowsDpcppComponent(f.output, original), /ordered payloads/);

    writeArchive(changed);
    f.edit(v => { v.files["lib/ur_loader.lib"] = fileHash(changed); });
    fs.appendFileSync(f.links.libraries[0], "changed");
    assert.throws(() => matchWindowsDpcppComponent(f.output, original), /provenance changed/);
  });
});

test.describe("Self-contained Windows static component transport", () => {
  componentTest("survives original SDK removal and relocation while hashing all 17 payloads and the manifest", f => {
    const produced = f.produce();
    assert.equal(Object.keys(produced.files).length, 18);
    assert.ok(produced.files[path.join(f.output, "component.json")]);
    fs.rmSync(f.input, { recursive: true });
    const moved = path.join(f.root, "moved");
    fs.renameSync(f.output, moved);
    const r = windowsDpcppComponentInputs(moved);
    assert.ok(r.link.libraries.every(n => n.startsWith(moved + path.sep)));
    assert.equal(Object.keys(r.files).length, 18);
  });

  componentTest("refuses modified, extra, missing, unindexed, reclassified, symlinked, or overlapping payloads", f => {
    f.produce();
    assert.throws(() => f.produce(), /new and canonical/);
    assert.throws(() => stageWindowsDpcppComponent(f.links, { path: "/p", sha256: "0".repeat(64) }, path.join(f.input, "nested")), /overlaps/);

    const payload = path.join(f.output, "lib/ur_loader.lib"), manifest = path.join(f.output, "component.json");
    fs.appendFileSync(payload, "changed");
    assert.throws(() => windowsDpcppComponentInputs(f.output), /changed/);
    writeArchive(payload);
    const extra = writeArchive(path.join(f.output, "lib/extra.lib"));
    assert.throws(() => windowsDpcppComponentInputs(f.output), /Unrecorded/);
    fs.unlinkSync(extra);
    fs.unlinkSync(payload);
    assert.throws(() => windowsDpcppComponentInputs(f.output), /ENOENT/);
    writeArchive(payload);

    if (process.platform !== "win32") {
      withSymlinkSwap(payload, path.join(f.root, "same.lib"), false, () => assert.throws(() => windowsDpcppComponentInputs(f.output), /changed/));
      withSymlinkSwap(manifest, path.join(f.root, "manifest.json"), false, () => assert.throws(() => windowsDpcppComponentInputs(f.output), /regular local/));
    }

    const original = fs.readFileSync(manifest);
    assertThrowsEach(change => {
      fs.writeFileSync(manifest, original);
      f.edit(change);
      return windowsDpcppComponentInputs(f.output);
    }, [
      [ r => { delete r.files["lib/ur_loader.lib"]; }, /membership differs/ ],
      [ r => { r.link.libraries.push("lib/compiler.lib"); }, /Incomplete/ ],
      [ r => { r.link.libraries.reverse(); }, /membership/ ],
      [ r => { r.producer.extra = true; }, /receipt/ ],
      [ r => { r.extra = true; }, /receipt/ ],
      [ r => { r.kind = "dpcpp-linux"; }, /receipt/ ],
      [ r => { r.pins.source = "0".repeat(40); }, /receipt/ ],
      [ r => { r.publicationQualified = true; }, /receipt/ ],
    ]);
  });
});

test.describe("Windows component source-build integration", () => {
  componentTest("preserves explicit link order, CUDA image neutrality, and vendor NVRTC archive rules", (f, t) => {
    const plain = windowsDpcppSdkInputs(f.links);
    assert.deepEqual(plain, { link: f.links, files: {}});
    assert.notEqual(plain.link.libraries, f.links.libraries);

    const sdk = { ...f.links, includeRoots: [ f.root ], nvmlHeader: path.join(f.root, "nvml.h"),
      hipDriverLibrary: path.join(f.root, "amdhip64.lib"), cudaImages: path.join(f.root, "cuda-images.inc") };
    const original = structuredClone(sdk), config = controller_1(f.root, sdk), withoutImages = controller_1(f.root, { ...sdk });
    delete withoutImages.application.sdk.cudaImages;
    assert.deepEqual(windowsDpcppSdkInputs(sdk), { link: f.links, files: {}});
    assert.deepEqual(sdk, original);
    assert.ok(explicitInputFiles(config).includes(sdk.nvmlHeader));
    assert.deepEqual(linkCommand(config, [], "/output.exe", "/output.map"), linkCommand(withoutImages, [], "/output.exe", "/output.map"));

    assertThrowsEach(value => windowsDpcppSdkInputs({ ...f.links, cudaImages: value }),
      [ undefined, null, "relative.inc", path.join(f.root, "images.bin"), path.join(f.root, "bad\tpath.inc") ],
      /absolute Windows CUDA image include/);
    assert.throws(() => windowsDpcppSdkInputs({ ...f.links, cudaImages: path.join(f.root, "images.inc"), nvrtcSdk: path.join(f.root, "nvrtc") }),
      /mutually exclusive/);

    if (process.platform === "linux") {
      const vendor = vendorNvrtcFixture(f.root);
      t.mock.method(nvrtcProducer, "nvrtcSdkInputs", (platform, root) => {
        assert.equal(platform, "windows");
        assert.equal(root, vendor.root);
        return { receipt: vendor.receipt, receiptFile: vendor.receiptFile, receiptSha256: vendor.receiptSha256, files: vendor.files };
      });
      const nvrtcSdk = { ...emptySdk, libraries: [ path.join(f.root, "bcrypt.lib"), ...vendor.libraries, path.join(f.root, "cudart.lib") ], nvrtcSdk: vendor.root };
      const selected = windowsDpcppSdkInputs(nvrtcSdk);
      assert.deepEqual(selected.link, { libraries: nvrtcSdk.libraries, wholeArchives: [], objects: []});
      assert.deepEqual(selected.files, vendor.files);
      const alias = writeArchive(path.join(f.root, "old-sdk/nvrtc_static.lib"));
      assertThrowsEach(libraries => windowsDpcppSdkInputs({ ...emptySdk, libraries, nvrtcSdk: vendor.root }),
        [ vendor.libraries.slice(1), [ ...vendor.libraries, alias ]], /select each admitted vendor NVRTC archive exactly once/);
    }
    const platform = Object.getOwnPropertyDescriptor(process, "platform");
    Object.defineProperty(process, "platform", { value: "win32", configurable: true });
    try {
      assert.throws(() => windowsDpcppSdkInputs({ ...f.links, nvrtcSdk: path.join(f.root, "nvrtc-sdk") }), /Linux-bound.*Linux cross-build host/);
    } finally { Object.defineProperty(process, "platform", platform); }
  });

  componentTest("expands host and DPC++ components in linker order and enforces duplicate, bound, and HIP driver rules", (f, t) => {
    assert.throws(() => windowsDpcppSdkInputs({ ...f.links, dpcppComponent: f.output }), /ENOENT/);
    const installed = f.produce();
    const onlyComponent = windowsDpcppSdkInputs({ ...emptySdk, dpcppComponent: f.output });
    assert.deepEqual(onlyComponent, installed);
    assert.ok(onlyComponent.link.wholeArchives.length === 2 && onlyComponent.link.objects.length === 2 &&
      !onlyComponent.link.libraries.some(n => n.endsWith("ze_loader.lib")));

    const withExtra = { ...emptySdk, libraries: [ path.join(f.root, "other.lib") ], dpcppComponent: f.output }, snapshot = structuredClone(withExtra);
    assert.deepEqual(windowsDpcppSdkInputs(withExtra).link.libraries, [ ...withExtra.libraries, ...installed.link.libraries ]);
    assert.deepEqual(withExtra, snapshot);

    const hostRoot = path.join(f.root, "host-component"), hostLib = path.join(hostRoot, "lib/acpp.lib");
    const hostManifest = path.join(hostRoot, "component.json"), hip = path.join(f.root, "amdhip64.lib");
    const hostFiles = { [hostManifest]: "a".repeat(64), [hostLib]: "b".repeat(64) };
    let hostResponse = { link: { libraries: [ hostLib ]}, files: hostFiles, provenance: {}, runtimeInputs: { amdhip64: hip, cudartStatic: hostLib }};
    t.mock.method(hostComponentReader, "windowsHostComponentInputs", root => { assert.equal(root, hostRoot); return hostResponse; });

    const extra = path.join(f.root, "extra.lib");
    const selected = windowsDpcppSdkInputs({ ...emptySdk, libraries: [ extra ], hostComponent: hostRoot, dpcppComponent: f.output });
    assert.deepEqual(selected.link, { libraries: [ extra, hostLib, ...installed.link.libraries ],
      wholeArchives: installed.link.wholeArchives, objects: installed.link.objects });
    assert.deepEqual(selected.files, { ...hostFiles, ...installed.files });

    const common = { includeRoots: [ f.root ], nvmlHeader: path.join(f.root, "nvml.h"), hipDriverLibrary: hip };
    const compact = controller_1(f.root, { ...common, ...emptySdk, hostComponent: hostRoot, dpcppComponent: f.output });
    const expanded = controller_1(f.root, { ...common, libraries: [ hostLib, ...installed.link.libraries ],
      wholeArchives: installed.link.wholeArchives, objects: installed.link.objects });
    assert.deepEqual(linkCommand(compact, [], "/output.exe", "/output.map"), linkCommand(expanded, [], "/output.exe", "/output.map"));
    for (const file of [ path.join(f.output, "component.json"), hostManifest, hostLib ]) { assert.ok(explicitInputFiles(compact).includes(file)); }

    assertThrowsEach(root => windowsDpcppSdkInputs({ ...f.links, hostComponent: root }), [ undefined, null, "relative", "", 1 ], /absolute Windows host component root/);
    assertThrowsEach(val => windowsDpcppSdkInputs({ ...f.links, dpcppComponent: val }), [ undefined, null, "relative", "", 1, path.join(f.root, "tab\troot") ], /component root/);
    assert.throws(() => windowsDpcppSdkInputs({ ...f.links, injected: true }), /Invalid Windows SDK component selections/);

    const lib = f.links.libraries[0], other = path.join(f.root, "other", path.basename(lib));
    assert.equal(windowsDpcppSdkInputs({ ...f.links, libraries: [ ...f.links.libraries, other ]}).link.libraries.at(-1), other);
    assertThrowsEach(sdk => windowsDpcppSdkInputs(sdk), [
      { ...emptySdk, libraries: [ installed.link.libraries[0] ], dpcppComponent: f.output },
      { ...f.links, libraries: [ ...f.links.libraries, lib.toUpperCase() ]},
      { ...f.links, wholeArchives: [ ...f.links.wholeArchives, lib ]},
    ], /Duplicate/);
    assert.throws(() => windowsDpcppSdkInputs({ ...f.links, libraries: Array(513).fill("/file.lib") }), /bounded/);
    assertThrowsEach(file => windowsDpcppSdkInputs({ ...f.links, objects: [ file ]}),
      [ "/payload.dll", "/payload\t.obj", "/payload\n.obj", "/payload\x7f.obj" ], /bounded/);

    hostResponse = { link: { libraries: []}, files: { [path.join(f.output, "component.json")]: "a".repeat(64) }, provenance: {}};
    assert.throws(() => windowsDpcppSdkInputs({ ...emptySdk, hostComponent: hostRoot, dpcppComponent: f.output }), /Duplicate Windows SDK component receipt\/input/);

    const driver = path.join(hostRoot, "runtime/amdhip64.lib"), cudart = path.join(hostRoot, "runtime/cudart_static.lib");
    hostResponse = { link: { libraries: [ cudart ]}, files: { [driver]: "a".repeat(64), [cudart]: "b".repeat(64) }, provenance: {},
      runtimeInputs: { amdhip64: driver, cudartStatic: cudart }};
    const driverSdk = { ...emptySdk, includeRoots: [ f.root ], nvmlHeader: path.join(f.root, "nvml.h"), hipDriverLibrary: driver, hostComponent: hostRoot };
    const driverSelected = windowsDpcppSdkInputs(driverSdk);
    assert.deepEqual(driverSelected.link.libraries, [ cudart ]);
    assert.equal(driverSelected.files[driver], "a".repeat(64));
    assert.throws(() => windowsDpcppSdkInputs({ ...driverSdk, hipDriverLibrary: path.join(f.root, "other-amdhip64.lib") }), /HIP driver library must match/);
    assert.throws(() => windowsDpcppSdkInputs({ ...driverSdk, libraries: [ cudart ]}), /Duplicate Windows SDK/);

    f.edit(r => { r.producer.sha256 = "2".repeat(64); });
    assert.throws(() => verifyWindowsApplicationFiles(onlyComponent.files), /input changed/);
  });
});
