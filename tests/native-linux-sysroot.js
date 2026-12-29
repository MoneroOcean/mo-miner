"use strict";

const { test, assert, fs, path, assertProperties, directoryTest, expectRun, plainTempDir, tempDir, testValue,
  writeArchive, testRows, repo, assertRows, editJson, fixtureTests, mkdir, readJson, rewriteReadOnly, sha256,
  llvmProducer, receiptNames, sha256: digest, spawnSync, assertFields, fixtureTest, runNode, testCases, writeFile,
  writeJson, isDeepStrictEqual, elfExecutable, nativePeFixture } = require("./common/host-test");
const sysroot = require("../scripts/native-linux-sysroot");
const { sysrootArchiveCatalog, libdrmArchiveCatalog } = require("../scripts/fetch-native-sdk-sources");
const { libdrmPin } = require("../scripts/build-native-libdrm");
const { nativeSdkEnvironment } = require("../scripts/build-environment");
const { fileHash, sourceInputs } = require("../scripts/build-source-inputs");
const { linuxLlvmToolHandoffInputs, exportLinuxLlvmTools, linuxLlvmAcppFrontendInputs, exportLinuxLlvmAcppFrontend,
  exportLinuxLlvmSdk, linuxLlvmSdkHandoffInputs } = require("../scripts/native-linux-llvm-tools");
const { windowsLlvmSdkPlan } = require("../scripts/build-native-windows-llvm-sdk");
const { archiveName, archiveSha256 } = require("../scripts/native-llvm-sdk");
const recipe = require("../scripts/native-ci-linux-sources");
const realCi = require("../scripts/native-ci-job");
const { packagePlan, preflightPackage, packageNative } = require("../scripts/ci/package-native");
const { fileBinding, ciRun, suffix, packingTool, releaseCandidate } = require("./common/rest-build-release");
const { prepareNativePackingTool } = require("../scripts/build-local-native-command");
const { packingPlan, packNative } = require("../scripts/ci/pack-native");
const toolCatalog = require("../scripts/native-packing-tool.json");
const { packNativeRelease } = require("../scripts/pack-native-executable");

// A real prepared sysroot is opt-in: point MOM_TEST_SYSROOT_PACKAGES at a verified `fetch-native-sdk-sources.js sysroot` output.
const packages = process.env["MOM_TEST_SYSROOT_PACKAGES"];

/** Configure a tiny CMake project with the generated toolchain and report what find_* resolved.
 * The host C compiler is enough: the probe only exercises CMake's search policy. */
function assertToolchainSearch(t, prepared) {
  const work = fs.realpathSync(tempDir(t, "mom-sysroot-cmake-"));
  const sdk = path.join(path.dirname(path.dirname(prepared.root)), "fixture-sdk");
  writeArchive(path.join(sdk, "lib/libfixture.a"));
  fs.writeFileSync(path.join(work, "CMakeLists.txt"), [ "cmake_minimum_required(VERSION 3.20)", "project(probe C)",
    "find_library(PROBE_LIBC c)", "find_path(PROBE_STDIO stdio.h)", "find_library(PROBE_NUMA numa)",
    "find_path(PROBE_ZLIB zlib.h)", "find_library(PROBE_LIBZ z)", "find_library(PROBE_SDK fixture HINTS " + path.join(sdk, "lib") + ")",
    "find_program(PROBE_CMAKE cmake)",
    // eslint-disable-next-line no-template-curly-in-string -- CMake, not JavaScript, expands these variables.
    'foreach(name LIBC STDIO NUMA ZLIB LIBZ SDK CMAKE)\n  message(STATUS "PROBE_${name}=${PROBE_${name}}")\nendforeach()', "" ].join("\n"));
  const result = expectRun("cmake", [ "-S", work, "-B", path.join(work, "build"),
    "-DCMAKE_TOOLCHAIN_FILE=" + prepared.toolchain ], { timeout: 120000 });
  const found = Object.fromEntries([ ...result.stdout.matchAll(/PROBE_([A-Z]+)=(.*)/g) ].map(match => [ match[1], match[2] ]));
  const lib = path.join(prepared.root, "usr/lib/x86_64-linux-gnu");
  assert.equal(found["LIBC"], path.join(lib, "libc.so"), "system libraries resolve inside the sysroot");
  assert.equal(found["STDIO"], path.join(prepared.root, "usr/include"));
  assert.equal(found["NUMA"], path.join(lib, "libnuma.a"));
  assert.equal(found["ZLIB"], "PROBE_ZLIB-NOTFOUND", "host-only headers are not visible");
  assert.equal(found["LIBZ"], "PROBE_LIBZ-NOTFOUND", "host-only libraries are not visible");
  assert.equal(found["SDK"], path.join(sdk, "lib/libfixture.a"), "SDK outputs beside the sysroot stay searchable");
  assert.ok(path.isAbsolute(found["CMAKE"] || "") && !(found["CMAKE"] || "").startsWith(prepared.root), "programs still come from the host");
}

test.describe("glibc 2.31 Linux sysroot", () => {
  test("the baseline is the single glibc 2.31 floor and every pin is a mirrored focal/PPA package", () => {
    assert.equal(sysroot.linuxGlibcBaseline, "2.31");
    assert.deepEqual(sysroot.linuxSysrootPackages.map(row => row.package).sort(),
      [ "libc6", "libc6-dev", "libcrypt-dev",
        "libelf-dev", "libgcc-14-dev", "libgcc-s1", "libnuma-dev", "libstdc++-14-dev", "linux-libc-dev" ]);
    for (const row of sysroot.linuxSysrootPackages) {
      assert.match(row.sha256, /^[0-9a-f]{64}$/);
      assert.match(row.asset, /^[a-z0-9.+-]+_[A-Za-z0-9.+-]+_amd64\.deb$/);
      assert.doesNotMatch(row.asset, /[~+]/, "mirror asset names spell ~ as . and libstdc++ as libstdcxx");
    }
  });

  test("fetches only from the pinned mirror release, keyed by package stem", () => {
    const catalog = sysrootArchiveCatalog();
    assert.equal(Object.keys(catalog).length, sysroot.linuxSysrootPackages.length);
    for (const [ key, row ] of Object.entries(catalog)) {
      assert.equal(row.url, sysroot.linuxSysrootRelease + row.fileName);
      assert.equal(key, row.fileName.split("_")[0]);
    }
    assert.ok(sysroot.linuxSysrootRelease.startsWith("https://github.com/MoneroOcean/mo-miner/releases/download/sysroot-inputs-v1/"));
    assert.deepEqual(libdrmArchiveCatalog().libdrm, { fileName: libdrmPin.fileName, sha256: libdrmPin.sha256, url: libdrmPin.url });
    assert.throws(() => sysrootArchiveCatalog({ libc6: { sha256: "0".repeat(64) }}), /exact pinned package cohort/);
  });

  test("the receipt identity is location-independent and changes with any pin", () => {
    const text = JSON.stringify(sysroot.linuxSysrootReceipt(), null, 2) + "\n";
    assert.equal(require("node:crypto").createHash("sha256").update(text).digest("hex"), sysroot.linuxSysrootReceiptSha256);
    assert.doesNotMatch(text, /\/tmp|\/home/);
    assert.equal(sysroot.linuxSysrootReceipt().treeSha256, sysroot.linuxSysrootTreeSha256);
  });

  test("producer receipts must name the current sysroot receipt", () => {
    const record = sysroot.linuxSysrootRecord({ receiptSha256: sysroot.linuxSysrootReceiptSha256 });
    sysroot.verifyLinuxSysrootRecord(record, "Fixture SDK");
    assert.throws(() => sysroot.verifyLinuxSysrootRecord(undefined, "Fixture SDK"), /Fixture SDK was not built against the pinned glibc 2\.31 sysroot/);
    assert.throws(() => sysroot.verifyLinuxSysrootRecord({ ...record, receiptSha256: "0".repeat(64) }, "Fixture SDK"), /rebuild it/);
  });

  test("ambient Intel compiler configuration, pkg-config and toolchain variables are rejected, not inherited", { skip: process.platform !== "linux" }, () => {
    for (const name of [ "ICXCFG", "ICPXCFG", "PKG_CONFIG_PATH", "PKG_CONFIG_LIBDIR", "PKG_CONFIG_SYSROOT_DIR" ]) {
      assert.throws(() => sysroot.applyLinuxSysrootEnvironment({ PATH: "/usr/bin", [name]: "/host" }), new RegExp("Unset " + name));
      assert.throws(() => nativeSdkEnvironment({ PATH: "/usr/bin", [name]: "/host" }), new RegExp("Unset " + name));
    }
    assert.throws(() => sysroot.applyLinuxSysrootEnvironment({ CMAKE_TOOLCHAIN_FILE: "/host.cmake" }), /Unset CMAKE_TOOLCHAIN_FILE/);
    assert.deepEqual(sysroot.applyLinuxSysrootEnvironment({ PATH: "/usr/bin" }), { PATH: "/usr/bin" });
    assert.throws(() => sysroot.applyLinuxSysrootEnvironment({ MOM_LINUX_SYSROOT_SHA256: "0".repeat(64) }), /does not identify/);
    assert.throws(() => sysroot.requireLinuxSysroot({}), /require MOM_LINUX_SYSROOT/);
    assert.equal(sysroot.linuxSysrootToolchain({}), undefined);
    assert.equal(sysroot.linuxSysrootToolchain({ MOM_LINUX_SYSROOT: "/work/sysroot" }),
      "/work/sysroot/toolchain.cmake");
  });

  test("tool identity text does not depend on whether the sysroot's compiler configuration is selected", () => {
    const plain = "Intel(R) oneAPI DPC++/C++ Compiler 2026.2.0\nTarget: x86_64-unknown-linux-gnu\nInstalledDir: /opt/intel/bin\n";
    assert.equal(sysroot.compilerIdentityText(plain + "Configuration file: /work/sysroot/compiler.cfg\n"), plain);
    assert.equal(sysroot.compilerIdentityText(plain), plain);
  });

  testValue("non-Intel drivers receive the sysroot and its focal GCC 14 installation explicitly",
    assert.deepEqual, () => sysroot.linuxSysrootFlags({ root: "/s/root", gccInstallDir: "/s/root/usr/lib/gcc/x86_64-linux-gnu/14" }),
    [ "--sysroot=/s/root", "--gcc-install-dir=/s/root/usr/lib/gcc/x86_64-linux-gnu/14" ]);

  directoryTest("the tree digest covers paths, contents and link targets and rejects absolute links", "mom-sysroot-digest-", (root) => {
    fs.mkdirSync(path.join(root, "usr/lib"), { recursive: true });
    fs.writeFileSync(path.join(root, "usr/lib/libc.so"), "GROUP ( /lib/libc.so.6 )\n");
    fs.symlinkSync("../../lib/libc.so.6", path.join(root, "usr/lib/libc.so.6"));
    const first = sysroot.treeDigest(root);
    assert.equal(first.entries, 4);
    assert.deepEqual(sysroot.treeDigest(root), first);
    fs.writeFileSync(path.join(root, "usr/lib/libc.so"), "changed\n");
    assert.notEqual(sysroot.treeDigest(root).sha256, first.sha256);
    fs.symlinkSync("/lib/libdl.so.2", path.join(root, "usr/lib/libdl.so"));
    assert.throws(() => sysroot.treeDigest(root), /absolute symlink/);
  });

  test("prepares the pinned tree, compiler configuration and CMake toolchain", { skip: !packages || process.platform !== "linux" }, t => {
    const parent = fs.realpathSync(plainTempDir(t, "mom-sysroot-")), output = path.join(parent, "sysroot");
    const prepared = sysroot.prepareLinuxSysroot(packages || "", output);
    assert.equal(prepared.receiptSha256, sysroot.linuxSysrootReceiptSha256);
    assert.equal(fs.readFileSync(prepared.compilerConfig, "utf8"), `--sysroot=${prepared.root}\n--gcc-install-dir=${prepared.gccInstallDir}\n`);
    assertToolchainSearch(t, prepared);
    for (const file of [ "usr/lib/gcc/x86_64-linux-gnu/14/libstdc++.a", "usr/lib/x86_64-linux-gnu/libelf.a", "usr/lib/x86_64-linux-gnu/libnuma.a",
      "usr/share/doc/libelf-dev/copyright" ]) {
      assert.ok(fs.statSync(path.join(prepared.root, file)).isFile(), file);
    }
    const environment = sysroot.applyLinuxSysrootEnvironment({ MOM_LINUX_SYSROOT: output });
    assertProperties(environment, { ICPXCFG: prepared.compilerConfig, CMAKE_TOOLCHAIN_FILE: prepared.toolchain });
    assert.deepEqual(sysroot.applyLinuxSysrootEnvironment(environment), environment, "an applied environment stays idempotent");
    fs.appendFileSync(path.join(prepared.root, "usr/include/stdio.h"), "\n");
    assert.throws(() => require("node:child_process").execFileSync(process.execPath, [ path.join(__dirname, "../scripts/native-linux-sysroot.js"), "audit", output ],
      { stdio: "pipe" }), /tree changed/);
  });
});

const recipeFiles = [ "scripts/native-linux-llvm-tools.js", "scripts/build-native-llvm-sdk.js", "scripts/native-llvm-sdk.js",
  "scripts/native-audit.js", "scripts/build-source-inputs.js", "scripts/native-ci-job.js" ];
const toolFiles = [ "bin/lld", "bin/llvm-nm", "bin/llvm-ar", "bin/llvm-readobj", "bin/llvm-objcopy",
  "bin/llvm-rc", "bin/llvm-ml", "bin/llvm-tblgen", "bin/clang-tblgen" ];
const aliases = { "bin/lld-link": "lld", "bin/llvm-lib": "llvm-ar", "bin/llvm-ranlib": "llvm-ar" };
const fixtureArchiveName = "llvm-project-fixture.tar.xz";

function fixture(t) {
  const { root, admitted, sdkRoot, addFile, alias, audit } = llvmProducer(t, "mom-linux-llvm-tools-test-");
  const bundle = path.join(root, "bundle"), resourceRoot = path.join(sdkRoot, "lib/clang/21/include");
  const archive = path.join(admitted, fixtureArchiveName), archiveBytes = Buffer.from("fixture-only locked archive bytes\n");
  const archiveSha256 = sha256(archiveBytes), policy = { testOnlySourceArchiveName: fixtureArchiveName, testOnlySourceArchiveSha256: archiveSha256 };
  mkdir(path.join(admitted, "receipts"));
  fs.writeFileSync(archive, archiveBytes, { flag: "wx", mode: 0o644 });
  for (const name of toolFiles) { addFile(name, "fixture executable " + path.basename(name) + "\n", 0o755); }
  for (const [ name, target ] of Object.entries(aliases)) { alias(name, target); }
  addFile("bin/clang-21", "fixture LLVM 21 clang frontend\n", 0o755);
  alias("bin/clang", "clang-21");
  alias("bin/clang++", "clang");
  addFile("lib/clang/21/include/stddef.h", "/* resource header fixture */\n", 0o644);
  addFile("lib/clang/21/include/include-fixed/limits.h", "/* nested resource fixture */\n", 0o644);
  const result = audit({ archive, archiveSha256, archives: 0, phase: "fixture-phase",
    configure: { fixture: "configure" }, sourceState: { fixture: "source" }, sourceInputs: { fixture: "inputs" }});
  const recipe = sourceInputs(repo, [], recipeFiles), files = [], inputFiles = [];
  function copy(relative, source) {
    const destination = path.join(bundle, relative), { size, mode } = fs.statSync(source), sha256 = fileHash(source);
    mkdir(path.dirname(destination));
    fs.copyFileSync(source, destination);
    fs.chmodSync(destination, mode & 0o777);
    files.push({ path: relative, type: "file", bytes: size, sha256, mode: mode & 0o777 });
    inputFiles.push(source);
    return { path: relative, sha256 };
  }
  copy(fixtureArchiveName, archive);
  for (const name of toolFiles) { copy(name, path.join(sdkRoot, name)); }
  for (const [ name, target ] of Object.entries(aliases)) {
    fs.symlinkSync(target, path.join(bundle, name));
    files.push({ path: name, type: "symlink", target });
  }
  const receipts = Object.fromEntries(receiptNames.map(name => [ name, copy("receipts/" + name, path.join(admitted, name)) ]));
  const handoff = { version: 1, format: "mom-linux-llvm-tools-handoff-v1", runId: result.runId, buildOnly: true, compiled: true,
    publicationQualified: false, archiveSha256, sourceArchive: { path: fixtureArchiveName, bytes: archiveBytes.length, sha256: archiveSha256 },
    receipts, files: files.sort((left, right) => left.path.localeCompare(right.path)), recipe };
  const handoffPath = path.join(bundle, "handoff.json"); fs.writeFileSync(handoffPath, JSON.stringify(handoff, null, 2) + "\n", { flag: "wx", mode: 0o444 });
  return { root, admitted, bundle, resourceRoot, policy, handoffPath, handoff,
    readWithCurrentPin: () => linuxLlvmToolHandoffInputs(bundle, { handoffSha256: fileHash(handoffPath) }, policy),
    sdkSnapshot: result.sdk.snapshot, result, inputFiles,
    exportFrontend: (output, snapshot = result) => exportLinuxLlvmAcppFrontend(admitted, output, () => snapshot, policy),
    exportTools: output => exportLinuxLlvmTools(admitted, output, () => result, policy),
  };
}

function repinFile(handoffPath, member, receipt) {
  const handoff = readJson(handoffPath), file = path.join(path.dirname(handoffPath), member);
  const row = handoff.files.find(item => item.path === member), stat = fs.statSync(file);
  assert.ok(row, "missing manifest entry for " + member);
  Object.assign(row, { bytes: stat.size, sha256: fileHash(file), mode: stat.mode & 0o777 });
  if (receipt) {
    assert.ok(handoff.receipts[receipt], "missing receipt cross-reference");
    handoff.receipts[receipt].sha256 = row.sha256;
  }
  return replaceHandoff(handoffPath, handoff);
}

function replaceHandoff(handoffPath, handoff) {
  rewriteReadOnly(handoffPath, JSON.stringify(handoff, null, 2) + "\n");
  return fileHash(handoffPath);
}

const toolTest = fixtureTests({}, fixture);

test.describe("Linux LLVM tool handoff", { skip: process.platform !== "linux" }, () => {
  toolTest("reads a tiny externally pinned bundle with all nine tools, three aliases, source, and original receipts", f => {
    const hashes = new Map(f.inputFiles.map(file => [ file, fileHash(file) ])),
      result = f.readWithCurrentPin();
    assertProperties(result, { toolRoot: path.join(f.bundle, "bin"), lldLink: path.join(f.bundle, "bin/lld-link"),
      llvmNm: path.join(f.bundle, "bin/llvm-nm"), sourceArchive: path.join(f.bundle, fixtureArchiveName) });
    assert.equal(Object.keys(result.files).length, 17);
    for (const name of [ "llvm-nm", "llvm-readobj", "llvm-objcopy" ]) {
      const relative = "bin/" + name;
      assert.equal(result.files[relative]?.sha256, fileHash(path.join(result.toolRoot, name)),
        "Windows GPU-factory inspection and isolation tools retain original producer pins");
      fs.accessSync(path.join(result.toolRoot, name), fs.constants.X_OK);
    }
    assert.deepEqual(fs.readlinkSync(path.join(f.bundle, "bin/lld-link")), "lld");
    assert.deepEqual(fs.readlinkSync(path.join(f.bundle, "bin/llvm-lib")), "llvm-ar");
    assert.deepEqual(fs.readlinkSync(path.join(f.bundle, "bin/llvm-ranlib")), "llvm-ar");
    for (const [ file, hash ] of hashes) { assert.equal(fileHash(file), hash, "reading the handoff leaves original admissions untouched"); }
  });

  toolTest("supplies every host utility required by the maintained Windows LLVM planner", f => {
    const admitted = f.readWithCurrentPin(),
      include = path.join(f.root, "include"), header = path.join(f.root, "windows.h"), overlay = path.join(f.root, "overlay.json");
    fs.writeFileSync(header, "/* planner fixture */\n", { flag: "wx" });
    fs.writeFileSync(overlay,
      JSON.stringify({ version: 0, roots: [{ type: "file", name: path.join(include, "windows.h"),
        "external-contents": header }]}) + "\n", { flag: "wx" });
    const descriptor = { version: 1, tools: { clangCl: path.join(f.root, "icx-cl"), lldLink: admitted.lldLink,
        llvmNm: admitted.llvmNm, clangResourceInclude: path.join(f.root, "resource") },
      windowsSdk: { overlay, sourceRoot: f.root, includeRoots: [ include ], libraryRoots: [ path.join(f.root, "lib") ],
        msvcLibraries: [ path.join(f.root, "lib/libcmt.lib") ], ucrtLibraries: [ path.join(f.root, "lib/libucrt.lib") ],
        importLibraries: [ path.join(f.root, "lib/kernel32.lib") ]}},
      plan = windowsLlvmSdkPlan(descriptor, path.join(f.root, archiveName), path.join(f.root, "configured"),
        { cmake: path.join(f.root, "cmake"), ninja: path.join(f.root, "ninja") }, 2);
    const hostTools = plan.nativeTools;
    for (const file of [ ...Object.values(hostTools), admitted.lldLink, admitted.llvmNm ]) {
      assert.ok(admitted.files["bin/" + path.basename(file)], "thin handoff omitted a maintained host tool: " + file);
      fs.accessSync(file, fs.constants.X_OK);
    }
  });

  toolTest("rejects wrong external pins before accepting bundle contents", f => {
    const correctSha = fileHash(f.handoffPath);
    assert.throws(() => linuxLlvmToolHandoffInputs(f.bundle, { handoffSha256: "0".repeat(64) }, f.policy), /external hash pin/);
    assert.throws(() => linuxLlvmToolHandoffInputs(f.bundle, { handoffSha256: correctSha }, { ...f.policy, testOnlySourceArchiveSha256: "0".repeat(64) }), /external hash pin|source archive/);
    const oversized = structuredClone(f.handoff);
    oversized.sourceArchive.bytes = 2 * 1024 ** 3 + 1;
    const oversizedSha = replaceHandoff(f.handoffPath, oversized);
    assert.throws(() => linuxLlvmToolHandoffInputs(f.bundle, { handoffSha256: oversizedSha }, f.policy), /invalid or differs from its external hash pin/);
  });

  testRows("rejects missing or extra payloads, escaping aliases, hardlinks, and file-byte drift", () => [
    [ "bin/llvm-ar", fs.unlinkSync, /missing or extra payload/ ],
    [ "bin/unselected-tool", file => fs.writeFileSync(file, "extra\n", { flag: "wx" }), /missing or extra payload/ ],
    [ "bin/lld-link", file => { fs.unlinkSync(file); fs.symlinkSync("../../outside", file); }, /alias differs/ ],
    [ "bin/lld", (file, root) => fs.linkSync(file, path.join(root, "external-link")), /singly-linked/ ],
    [ "bin/llvm-nm", file => fs.appendFileSync(file, "changed\n"), /differs from its external manifest/ ],
  ], ([ member, change, expected ], t) => {
    const f = fixture(t);
    change(path.join(f.bundle, member), f.root);
    assert.throws(f.readWithCurrentPin, expected, member);
  });

  toolTest("rejects re-pinned tool substitution against unchanged admitted SDK inventory", f => {
    const tool = path.join(f.bundle, "bin/lld"); fs.appendFileSync(tool, "substituted\n");
    const handoffSha256 = repinFile(f.handoffPath, "bin/lld");
    assert.throws(() => linuxLlvmToolHandoffInputs(f.bundle, { handoffSha256 }, f.policy), /snapshot|receipt|admitted|original/i,
      "a freshly rebound handoff manifest cannot authorize tool bytes absent from the copied SDK snapshot");
  });

  toolTest("rejects receipt cross-reference drift even after payload and handoff pins are recomputed", f => {
    const configuredPath = path.join(f.bundle, "receipts/configured.json");
    editJson(configuredPath, configured => { configured.planSha256 = "f".repeat(64); });
    const handoffSha256 = repinFile(f.handoffPath, "receipts/configured.json", "configured.json");
    assert.throws(() => linuxLlvmToolHandoffInputs(f.bundle, { handoffSha256 }, f.policy), /cross-references/);
  });

  toolTest("keeps production export bound to full public admission and the locked archive", f => {
    const output = path.join(f.root, "failed-export"), calls = [];
    const fakeReader = (root) => {
      calls.push(root);
      return { ...readJson(path.join(root, "result.json")),
        sdk: { ...f.sdkSnapshot, path: path.join(root, "sdk") }, plan: { output: root, prefix: path.join(root, "sdk") }, archiveSha256: "0".repeat(64) };
    };
    assert.throws(() => exportLinuxLlvmTools(f.admitted, output, fakeReader), /full public SDK admission/);
    assert.equal(calls.length, 1); assert.equal(fs.existsSync(output), false, "a mismatched locked source archive is rejected before output creation");
    const noAdmission = path.join(f.root, "no-admission"); fs.mkdirSync(noAdmission);
    assert.throws(() => exportLinuxLlvmTools(noAdmission, path.join(f.root, "default-reader-output")), /LLVM|receipt|admission/i);
    assert.equal(fs.existsSync(path.join(f.root, "default-reader-output")), false, "the public verifier remains the default export reader");
  });

  toolTest("exports only the admitted Clang 21 drivers and bounded resource headers for ACPP", f => {
    const output = path.join(f.root, "acpp-frontend"), exported = f.exportFrontend(output),
      frontend = linuxLlvmAcppFrontendInputs(output, { handoffSha256: exported.handoffSha256 }, f.policy),
      handoff = readJson(exported.handoffPath);
    assertProperties(frontend, { clang: path.join(output, "bin/clang"), clangxx: path.join(output, "bin/clang++"),
      resourceInclude: path.join(output, "lib/clang/21/include") });
    assert.equal(fs.realpathSync(frontend.clangxx), fs.realpathSync(frontend.clang));
    assert.equal(fs.realpathSync(frontend.clang), path.join(output, "bin/clang-21"));
    assertRows([ "bin/clang-21", "lib/clang/21/include/stddef.h", "lib/clang/21/include/include-fixed/limits.h" ], (file) =>
      assert.equal(frontend.files[file]?.sha256, f.sdkSnapshot.files[file].sha256));
    assert.equal(handoff.format, "mom-linux-llvm-acpp-frontend-handoff-v1");
    assert.deepEqual(handoff.frontend, { clang: "bin/clang", clangxx: "bin/clang++", resourceInclude: "lib/clang/21/include", version: "21.1.8" });
    assert.equal(Object.keys(frontend.files).some(name => name.endsWith(".a") || name.startsWith("include/llvm/")), false,
      "the ACPP role carries neither static LLVM archives nor LLVM development headers");

    const toolOutput = path.join(f.root, "default-tools"), toolExport = f.exportTools(toolOutput), defaultHandoff = readJson(toolExport.handoffPath);
    assert.equal(defaultHandoff.format, "mom-linux-llvm-tools-handoff-v1");
    assert.equal(Object.hasOwn(defaultHandoff, "frontend"), false);
    assert.equal((defaultHandoff.files).some(row => row.path.startsWith("lib/clang/21/include/")), false,
      "adding the frontend role leaves the default nine-tool payload selection unchanged");
  });

  toolTest("rejects missing, changed, unsafe, or over-bound frontend resources before export mutation", (missing, t) => {
    const output = path.join(missing.root, "missing-output");
    fs.unlinkSync(path.join(missing.resourceRoot, "stddef.h"));
    assert.throws(() => missing.exportFrontend(output), /resource include tree/);
    assert.equal(fs.existsSync(output), false, "resource completeness is established before creating the handoff root");

    const unsafe = fixture(t), symlink = path.join(unsafe.resourceRoot, "unsafe.h");
    fs.symlinkSync("../../../../../../outside.h", symlink);
    unsafe.result.sdk.snapshot.files["lib/clang/21/include/unsafe.h"] = { type: "symlink", target: "../../../../../../outside.h" };
    assert.throws(() => unsafe.exportFrontend(path.join(unsafe.root, "unsafe-output")), /unsupported or invalid member/);

    const oversized = fixture(t), largeSnapshot = structuredClone(oversized.result), prefix = "lib/clang/21/include/";
    for (let i = 0; i < 4095; i++) {
      largeSnapshot.sdk.snapshot.files[prefix + "synthetic-" + String(i).padStart(4, "0")] =
        { type: "file", bytes: 1, sha256: "0".repeat(64) };
    }
    const oversizedOutput = path.join(oversized.root, "oversized-output");
    assert.throws(() => oversized.exportFrontend(oversizedOutput, largeSnapshot), /exceed the member bound/);
    assert.equal(fs.existsSync(oversizedOutput), false, "the fixed 4096-member limit fails before output mutation");
  });

  toolTest("rejects stale frontend source recipes and cross-role bundles", f => {
    const output = path.join(f.root, "acpp-frontend"), exported = f.exportFrontend(output),
      defaultOutput = path.join(f.root, "default-tools"), defaultExport = f.exportTools(defaultOutput);
    assert.throws(() => linuxLlvmToolHandoffInputs(output, { handoffSha256: exported.handoffSha256 }, f.policy), /invalid or differs/);
    assert.throws(() => linuxLlvmAcppFrontendInputs(defaultOutput,
      { handoffSha256: defaultExport.handoffSha256 }, f.policy), /invalid or differs/);

    const handoff = readJson(exported.handoffPath);
    handoff.recipe.graph["scripts/native-linux-llvm-tools.js"] = "0".repeat(64);
    replaceHandoff(exported.handoffPath, handoff);
    assert.throws(() => linuxLlvmAcppFrontendInputs(output,
      { handoffSha256: fileHash(exported.handoffPath) }, f.policy), /source inputs are stale/);
  });

  toolTest("rejects frontend resource substitution against the producer snapshot", f => {
    const output = path.join(f.root, "acpp-frontend"), exported = f.exportFrontend(output),
      resource = path.join(output, "lib/clang/21/include/stddef.h");
    fs.appendFileSync(resource, "changed\n");
    const handoffSha256 = repinFile(exported.handoffPath, "lib/clang/21/include/stddef.h");
    assert.throws(() => linuxLlvmAcppFrontendInputs(output, { handoffSha256 }, f.policy), /original admitted SDK snapshot/);
  });
});

{
  function fixture(t, options = {}) {
    const { root, admitted, sdkRoot, addFile, alias, audit } = llvmProducer(t, "mom-linux-llvm-sdk-handoff-test-");
    const bundleParent = mkdir(path.join(root, "bundle-parent")), bundle = path.join(bundleParent, "linux-llvm-sdk");
    mkdir(path.join(sdkRoot, "lib", "empty-directory"));
    addFile("bin/llvm-config", "fixture llvm-config\n", 0o555);
    addFile("lib/libLLVM.so.21", "fixture LLVM shared library\n");
    alias("lib/libLLVM.so", "libLLVM.so.21");
    if (options.unsafeSymlink) { alias("bin/escape", "../../../../outside"); }
    const archive = path.join(root, archiveName);
    const result = audit({
      archive, archiveSha256, archives: 1, phase: "fixture", pretty: true,
      paths: { source: path.join(root, "source"), build: path.join(root, "build") },
      configure: { generator: "fixture" }, sourceState: { fixture: true }, sourceInputs: { [archive]: archiveSha256 },
      toolIdentity: { fixture: true }, extra: { catalog: { fixture: true }, reuse: { fixture: true }},
    });
    const readAdmission = () => readJson(path.join(admitted, "result.json"));
    return { root, admitted, sdkRoot, bundleParent, bundle, result,
      exportSdk: () => exportLinuxLlvmSdk(admitted, bundle, readAdmission) };
  }

  function sha256(file) { return digest(fs.readFileSync(file)); }

  const handoffTest = fixtureTests({}, fixture);

  test.describe("relocatable installed Linux LLVM SDK handoff", { skip: process.platform !== "linux" }, () => {
    handoffTest("full-admits once, preserves the original receipts, then reads after the source output is removed", f => {
      const before = Object.fromEntries(receiptNames.map(name => [ name, sha256(path.join(f.admitted, name)) ])),
        exported = f.exportSdk(),
        moved = path.join(f.bundleParent, "relocated-sdk");
      assertProperties(exported, { fileCount: 3, bytes: f.result.sdk.bytes });
      for (const name of receiptNames) {
        assert.equal(sha256(path.join(f.admitted, name)), before[name], "producer leaves original receipts untouched");
        assert.ok(fs.existsSync(path.join(f.bundle, name)), "original receipt stays at the handoff root");
      }
      assert.equal(fs.existsSync(path.join(f.bundle, "receipts")), false);
      fs.renameSync(f.bundle, moved);
      fs.rmSync(f.admitted, { recursive: true });
      const admitted = linuxLlvmSdkHandoffInputs(moved, { handoffSha256: exported.handoffSha256 });
      assert.equal(admitted.sdkRoot, path.join(moved, "sdk"));
      assert.equal(admitted.files["bin/llvm-config"]?.sha256, f.result.sdk.snapshot.files["bin/llvm-config"].sha256);
      assert.equal(admitted.files["lib/libLLVM.so"]?.target, "libLLVM.so.21");
      assert.ok(fs.statSync(path.join(admitted.sdkRoot, "lib/empty-directory")).isDirectory(), "empty SDK directories survive relocation");
    });

    handoffTest("rejects a wrong handoff pin", f => {
      const exported = f.exportSdk(),
        correct = { handoffSha256: exported.handoffSha256 };
      assert.throws(() => linuxLlvmSdkHandoffInputs(f.bundle, { ...correct, handoffSha256: "0".repeat(64) }), /external manifest pin|invalid or belongs/);
    });

    handoffTest("rejects an SDK symlink changed to escape the bundle", f => {
      const exported = f.exportSdk(),
        alias = path.join(f.bundle, "sdk/lib/libLLVM.so");
      fs.unlinkSync(alias); fs.symlinkSync("../../outside", alias);
      assert.throws(() => linuxLlvmSdkHandoffInputs(f.bundle, { handoffSha256: exported.handoffSha256 }),
        /inside the installed SDK|missing or extra members/);
    });

    handoffTest("rejects missing and extra installed members", (missing, t) => {
      const missExport = missing.exportSdk();
      fs.unlinkSync(path.join(missing.bundle, "sdk/bin/llvm-config"));
      assert.throws(() => linuxLlvmSdkHandoffInputs(missing.bundle, { handoffSha256: missExport.handoffSha256 }));

      const extra = fixture(t), extraExport = extra.exportSdk();
      fs.writeFileSync(path.join(extra.bundle, "sdk/unadmitted.txt"), "extra\n", { flag: "wx", mode: 0o444 });
      assert.throws(() => linuxLlvmSdkHandoffInputs(extra.bundle, { handoffSha256: extraExport.handoffSha256 }),
        /differs from its admitted receipt|missing or extra members/);
    });

    handoffTest("rejects overdeep installed trees before export", f => {
      fs.mkdirSync(path.join(f.sdkRoot, "deep/".repeat(33)), { recursive: true });
      assert.throws(f.exportSdk, /handoff tree is too deeply nested/);
    });

    test("rejects an escaping source symlink before export", t => {
      assert.throws(fixture(t, { unsafeSymlink: true }).exportSdk, /resolve to an existing path inside/);
    });

    test("rejects hard-linked, writable-by-others, and special-mode SDK files", t => {
      for (const mode of [ 0o666, 0o4555, 0o2555, 0o1555 ]) {
        const f = fixture(t), file = path.join(f.sdkRoot, "bin/llvm-config");
        fs.chmodSync(file, mode);
        assert.throws(f.exportSdk, /bounded canonical singly-linked regular file/, "rejects mode " + mode.toString(8));
      }
      const f = fixture(t), file = path.join(f.sdkRoot, "bin/llvm-config");
      fs.linkSync(file, path.join(f.root, "second-link"));
      assert.throws(f.exportSdk, /bounded canonical singly-linked regular file/);
    });

    handoffTest("checks receipt cross-links even when a new handoff pin is supplied", f => {
      const exported = f.exportSdk(),
        resultPath = path.join(f.bundle, "result.json"), handoffPath = path.join(f.bundle, "handoff.json");
      editJson(resultPath, result => { result.install.sha256 = "f".repeat(64); }, true);
      editJson(handoffPath, handoff => {
        handoff.receipts["result.json"].sha256 = sha256(resultPath);
        handoff.original.resultSha256 = sha256(resultPath);
      }, true);
      assert.throws(() => linuxLlvmSdkHandoffInputs(f.bundle,
        { handoffSha256: sha256(handoffPath) }), /inconsistent original receipt links/);
      assert.notEqual(exported.handoffSha256, sha256(handoffPath));
    });
  });
}

const repo_2 = path.resolve(__dirname, "..");
const state = {
  llvmSdk: "/work/llvm-sdk",
  images: { handoffRoot: "/work/cuda-image-handoff" },
  acppSdk: { sdkRoot: "/work/acpp-sdk" },
  acpp: { preparedCheckout: "/work/acpp-source" },
  dpcpp: { dpcppRoot: "/work/dpcpp", cudaRoot: "/work/cuda" },
  dpcppStatic: { staticComponent: "/work/static-dpcpp-component" },
  hermes: { source: "/work/hermes-source", sdkRoot: "/work/hermes-sdk" },
  rocm: { sdkRoot: "/work/rocm-sdk", runtimeOutput: "/work/rocm-runtime" },
  openmp: { sdkRoot: "/work/openmp-sdk" },
  zstd: { sdkRoot: "/work/zstd-sdk" },
  opensslSdk: "/work/openssl-sdk",
  ioSdk: "/work/io-sdk",
};
const tools = { cc: "/tools/icx", cxx: "/tools/icpx" };

test.describe("Shared Linux native SDK descriptor recipe", { skip: process.platform !== "linux" }, () => {
  test("builds the exact Linux source-composed SDK config from explicit state without CI env", () => {
    const linker = "/tools/compiler/ld.lld", image = "/work/cuda-image-handoff/cuda-images.inc",
      acppBuild = "/work/acpp-sdk/build", acppEnv = { CXX: tools.cxx, LLVM_CONFIG: "/work/llvm-sdk/bin/llvm-config",
        MOM_AOT_OPENMP_LIBRARY: "/work/openmp-sdk/sdk/libomp.a", MOM_AOT_ROCM_STATIC_ROOT: "/work/rocm-runtime/sdk",
        MOM_AOT_COMGR_RECEIPT: "/work/rocm-sdk/result.json", MOM_AOT_LLD_ROOT: "/work/llvm-sdk" };
    const expected = { version: 1,
      cpu: { env: { CC: tools.cc, CXX: tools.cxx }},
      gpu: {
        oneapi: { args: [ "/work/dpcpp" ], env: { MOM_AOT_ONEAPI_CXX: tools.cxx }},
        dpcpp: { args: [ "/work/dpcpp", "/work/cuda" ], env: { MOM_AOT_CUDA_IMAGES: image }},
        "dpcpp-opencl": { args: [ "/work/dpcpp" ]},
        "acpp-cuda": { args: [ "/work/acpp-source", acppBuild ], env: { ...acppEnv, MOM_AOT_CUDA_IMAGES: image }},
        "acpp-hip": { args: [ "/work/acpp-source", acppBuild ], env: acppEnv },
      },
      sdkSources: { acpp: "/work/acpp-sdk/result.json", hermes: "/work/hermes-sdk/result.json", rocm: "/work/rocm-runtime/result.json",
        cudaImages: image, openmpSdk: "/work/openmp-sdk", zstd: "/work/zstd-sdk" },
      controller: { source: "/work/hermes-sdk/source", build: "/work/hermes-sdk/build", openssl: "/work/openssl-sdk",
        io: "/work/io-sdk", cc: tools.cc, nvml: "/work/cuda/include/nvml.h" },
      sdk: { defaultCompiler: "oneapi", cxx: tools.cxx, flags: [], libraries: [],
        links: [ "--ld-path=" + linker, "-Wl,--threads=2", "-Wl,--thinlto-jobs=2",
          "-Wl,-T," + path.join(repo_2, "runtime/static-constructors.ld"), "/work/dpcpp/lib/libsycl-devicelib-host.a" ],
        sdkObjects: [], dpcppComponent: "/work/static-dpcpp-component" },
    };
    const githubKeys = Object.keys(process.env).filter(key => key.startsWith("GITHUB_") || key === "RUNNER_TEMP"),
      savedEnvironment = Object.fromEntries(githubKeys.map(key => [ key, process.env[key] ]));
    for (const key of githubKeys) { delete process.env[key]; }
    try { assert.deepEqual(recipe.linuxNativeSdkDescriptorConfig(state, tools, linker), expected); } finally { Object.assign(process.env, savedEnvironment); }
  });

  test("CI keeps re-exporting the shared recipe functions", () => {
    const ci = require("../scripts/native-ci-linux-release");
    assert.equal(ci.linuxNativeSdkDescriptorConfig, recipe.linuxNativeSdkDescriptorConfig);
    assert.equal(ci.linuxNativeSdkLldPath, recipe.linuxNativeSdkLldPath);
  });
});

const repoName = "owner/repo";
const toolPath = dir => [ dir, process.env.PATH || "/usr/bin:/bin" ].join(path.delimiter);

/** Build the late packaging job's same-run inputs with no candidate execution. */
function fixture_2(t, target = "linux") {
  const { temp, binary, env, roots, tree, stateRoot, incoming, handoff, sealTree } = ciRun(t, target);
  const receipt = (dir, name, record) => fileHash(writeJson(path.join(dir, name + ".json"), record, true)),
    cmakeDirectory = mkdir(path.join(temp, "cmake-bin")),
    cmakePath = writeFile(path.join(cmakeDirectory, "cmake"), "#!/bin/sh\nprintf 'cmake version 3.99.0\\n'\n", 0o755),
    repoRoot = path.join(temp, "repo"), noticeBody = path.join(repoRoot, "THIRD-PARTY-NOTICES.txt"),
    noticeManifest = path.join(repoRoot, "runtime/native-notice-review.json"),
    inputs = path.join(temp, "native-package-inputs"), calls = [], fault = {};

  writeJson(path.join(repoRoot, "package.json"), { version: "1.2.3" });
  const noticeBytes = Buffer.from("Fixture reviewed notices\n"), noticeDependencies = { fixture: { revision: "a".repeat(40) }},
    noticeSnapshot = { version: 1, notice: { bytes: noticeBytes.length, sha256: sha256(noticeBytes) }, dependencies: noticeDependencies },
    pinnedNoticeHash = fileHash(writeFile(noticeBody, noticeBytes)),
    pinnedManifestHash = fileHash(writeJson(noticeManifest, noticeSnapshot, true)),
    outputsFile = writeFile(env.GITHUB_OUTPUT, ""),
    magic = target === "linux" ? "\x7fELF" : "MZ", rawBytes = Buffer.alloc(96, target === "linux" ? 0x41 : 0x42);
  rawBytes.write(magic);
  const packedBytes = Buffer.concat([ Buffer.from(magic), Buffer.alloc(92, 0x50) ]),
    rawPath = writeFile(path.join(inputs, "raw", binary), rawBytes, 0o755), rawSha = sha256(rawBytes), packedSha = sha256(packedBytes),
    runTempConfig = path.join(temp, target === "linux" ? `native-linux-assembly-config-${suffix}.json` : `native-windows-application-config-${suffix}.json`),
    configBytes = JSON.stringify({ version: 1, buildOnly: true }), configHash = sha256(configBytes);
  writeFile(path.join(inputs, "packed-executable", binary), packedBytes, 0o755);

  const originalSourcePath = path.join(target === "linux" ? "/tmp" : temp,
      target === "linux" ? `mom-native-linux-application-${suffix}` : `native-windows-application-output-${suffix}`, binary),
    originalSource = { path: originalSourcePath, bytes: rawBytes.length, sha256: rawSha },
    originalProducerPath = path.join(path.dirname(originalSourcePath), "result.json");
  writeFile(path.join(tree.original, "application-config.json"), configBytes);
  const build = { buildOnly: true, publicationQualified: false },
    producerHash = receipt(tree.original, "result", { binary: originalSourcePath, bytes: rawBytes.length,
      sha256: rawSha, configHash, ...build }),
    entrypoint = (source, artifact, producer) => ({
      version: 1, target, configFile: runTempConfig, configHash, recipe: {}, source, artifact, ...build,
      componentHashes: { [producer]: producerHash }, producerReceipt: { path: producer, sha256: producerHash },
    }),
    originEntryHash = receipt(tree.original, "entrypoint", entrypoint(originalSource, originalSource, originalProducerPath));
  writeJson(path.join(tree.original, "handoff.json"), handoff(rawPath), true);

  const restoredPacked = path.join(stateRoot, roots.packed), packLogs = {};
  writeFile(path.join(tree.packed, binary), packedBytes, 0o755);
  for (const stage of [ "pack", "integrity", "restore" ]) {
    packLogs[stage] = { path: path.join(restoredPacked, stage + ".log"), sha256: fileHash(writeFile(path.join(tree.packed, stage + ".log"), stage + " log\n")) };
  }
  const source = { ...originalSource, path: path.join(temp, "native-raw", binary) },
    artifact = { path: path.join(restoredPacked, binary), bytes: packedBytes.length, sha256: packedSha },
    packedHash = receipt(tree.packed, "result", { source, artifact, ...build, logs: packLogs });
  writeJson(path.join(tree.packed, "entrypoint.json"), {
    ...entrypoint(source, artifact, path.join(temp, "native-raw", "result.json")),
    sourceEntrypoint: { path: path.join(stateRoot, roots.original, "entrypoint.json"), sha256: originEntryHash },
    packingReceipt: { path: path.join(restoredPacked, "result.json"), sha256: packedHash },
  }, true);

  Object.assign(env, { RAW_EXECUTABLE_SHA256: rawSha, GITHUB_WORKSPACE: repoRoot, MOM_CMAKE_PATH: cmakePath, PATH: toolPath(cmakeDirectory) });
  function seal({ preservePackedPin } = {}) {
    for (const [ kind, name ] of Object.entries(roots)) {
      const hash = sealTree(name);
      if (!(preservePackedPin && kind === "packed")) { env[kind.toUpperCase() + "_BUILD_BUNDLE_SHA256"] = hash; }
    }
    env.ORIGINAL_HANDOFF_SHA256 = fileHash(path.join(tree.original, "handoff.json"));
  }
  seal();

  const io = { stateRoot, workspace: repoRoot,
    ci: { admitStateMembers: (a, r, files, max) => realCi.admitStateMembers(a, r, files, fault.expansionLimit ?? max),
      packState: realCi.packState,
      extractState: (...args) => { calls.push({ stage: "extract" }); realCi.extractState(...args); } },
    checkNativeNoticeReview: (manifestPath, noticePath) => {
      calls.push({ stage: "notice-review", manifestPath, noticePath });
      const selectedNotice = noticePath || noticeBody,
        selected = { version: 1, notice: { bytes: fs.statSync(selectedNotice).size, sha256: fileHash(selectedNotice) }, dependencies: noticeDependencies };
      if (manifestPath !== undefined || selectedNotice !== noticeBody || fileHash(noticeManifest) !== pinnedManifestHash ||
          selected.notice.sha256 !== pinnedNoticeHash || !isDeepStrictEqual(readJson(noticeManifest), noticeSnapshot)) {
        throw new Error("fixture native notice review drift");
      }
      return selected;
    },
    auditNativeRelease: (entrypoint, options) => {
      calls.push({ stage: options?.archive ? "archive-audit" : "build-audit", entrypoint, options });
      if (fault.api === "pre-audit" && !options?.archive) { throw new Error("fixture pre-audit rejected"); }
      if (fault.api === "post-audit" && options?.archive) { throw new Error("fixture archive audit rejected"); }
      const answer = { scope: "build-audit", target, sourceSha256: rawSha, sha256: packedSha, bytes: packedBytes.length,
        buildEvidencePassed: true, runtimeTested: false, publicationQualified: false };
      return options?.archive ? { ...answer, archiveChecked: true, archiveSha256: fileHash(options.archive.path) } : answer;
    },
    packageNativeRelease: (entrypoint, tool, version, spawn, lateNotice) => {
      calls.push({ stage: "package", entrypoint, tool, version, spawn, lateNotice });
      mkdir(lateNotice.output);
      fs.copyFileSync(lateNotice.notices, path.join(lateNotice.output, "THIRD-PARTY-NOTICES.txt"));
      if (fault.api === "mutate-notice-body") { fs.appendFileSync(noticeBody, "changed during package\n"); }
      if (fault.api === "mutate-notice-manifest") { fs.appendFileSync(noticeManifest, " "); }
      const archivePath = writeFile(path.join(lateNotice.output, `mom-v${version}-${target === "win32" ? "win.zip" : "lin.tgz"}`), "fixture archive");
      writeFile(path.join(lateNotice.output, "native-package.json"), "fixture package receipt\n");
      return { archive: fileBinding(archivePath), executable: { ...artifact }, ...build,
        members: [ binary, "THIRD-PARTY-NOTICES.txt", ...(fault.api === "extra-members" ? [ "extra" ] : []) ]};
    } };
  return { env, calls, temp, roots, tree, incoming, rawPath, noticeBody, noticeManifest, cmakeDirectory, cmakePath,
    stateRoot, seal, fault, stages: () => calls.map(row => row.stage), call: name => calls.find(row => row.stage === name),
    output: () => fs.readFileSync(outputsFile, "utf8"), preflight: () => preflightPackage(env, io), package: () => packageNative(env, io) };
}

function assertPackageFails(t, mutate, pattern, blockedStages = [ "extract" ], emptyOut = false) {
  const f = fixture_2(t);
  if (typeof mutate === "function") { mutate(f); } else { Object.assign(f.fault, mutate); }
  assert.throws(f.package, pattern, f.fault.api);
  if (blockedStages.length) { assert.deepEqual(f.stages().filter(stage => blockedStages.includes(stage)), []); }
  if (emptyOut) { assert.equal(f.output(), ""); }
}

test.describe("SDK-free late native package job", { skip: process.platform !== "linux" && "Linux tar and state paths" }, () => {
  test("resolves canonical PATH CMake before downloads and reuses it for package and archive audit", t => {
    const f = fixture_2(t), realTool = path.join(f.cmakeDirectory, "cmake-real");
    fs.renameSync(f.cmakePath, realTool);
    fs.symlinkSync(realTool, f.cmakePath);
    const resolved = f.preflight();
    assert.equal(resolved, realTool);
    assert.equal(f.output(), `path=${realTool}\n`);
    f.env.MOM_CMAKE_PATH = resolved;
    f.package();
    assert.equal(f.call("package")?.tool, realTool);
    assert.equal(f.call("archive-audit")?.options?.archive?.tool, realTool);
  });

  testRows("missing, failing or malformed PATH CMake fails before artifact access", [[ "empty", "", /CMake is required/ ],
    [ "failing", "#!/bin/sh\nexit 3\n", /failed its version check/ ],
    [ "malformed", "#!/bin/sh\nprintf 'cmake version 3.bad\\n'\n", /invalid version banner/ ]], ([ name, script, expected ], t) => {
    const f = fixture_2(t), bin = mkdir(path.join(f.temp, name + "-bin"));
    if (script) { writeFile(path.join(bin, "cmake"), script, 0o755); }
    f.env.PATH = script ? toolPath(bin) : bin;
    assert.throws(f.preflight, expected);
    assert.equal(f.output(), "");
    assert.deepEqual(f.stages(), [ "notice-review" ]);
  });

  test("package CMake guard has no missing-path or symlink bypass", t => {
    const guard = /Resolved CMake path is missing/, blocked = [ "extract", "package", "archive-audit" ];
    assertPackageFails(t, f => delete f.env.MOM_CMAKE_PATH, guard, blocked);
    assertPackageFails(t, f => {
      const link = path.join(f.cmakeDirectory, "cmake-link");
      fs.symlinkSync(f.cmakePath, link);
      f.env.MOM_CMAKE_PATH = link;
    }, guard, blocked);
  });

  for (const target of [ "linux", "win32" ]) {
    test(`${target} restores the exact pinned provenance and uses only the existing package/audit APIs`, t => {
      const f = fixture_2(t, target), platform = target === "win32" ? "windows" : "linux";
      f.preflight();
      f.package();
      const stages = f.stages(), packaged = f.call("package");
      assert.deepEqual(stages.filter(stage => stage === "extract"), [ "extract", "extract" ]);
      assert.deepEqual(stages.filter(stage => stage.endsWith("audit")), [ "build-audit", "archive-audit" ]);
      assert.ok(packaged);
      assertFields(packaged, { entrypoint: path.join(f.stateRoot, f.roots.packed, "entrypoint.json"),
        tool: f.cmakePath, spawn: undefined, version: "1.2.3",
        lateNotice: { output: path.join(f.temp, `native-${platform}-package-output-${suffix}`), notices: f.noticeBody }});
      assert.equal(f.call("archive-audit")?.options?.archive?.tool, f.cmakePath);
      assert.deepEqual(f.calls.filter(r => r.stage === "notice-review").map(r => [ r.manifestPath, r.noticePath ]),
        [[ undefined, undefined ], [ undefined, f.noticeBody ]]);

      const metadataName = `native-${platform}-package-metadata-${suffix}`, metadataTar = path.join(f.temp, metadataName + ".tar"),
        archiveFile = path.join(packaged.lateNotice.output, `mom-v1.2.3-${target === "win32" ? "win.zip" : "lin.tgz"}`),
        reviewAudit = readJson(path.join(packaged.lateNotice.output, metadataName, "native-notice-review.json"));
      assert.deepEqual(realCi.listState(metadataTar, [ metadataName ], 60000).map(n => n.replace(/\/$/, "")).sort(),
        [ metadataName, ...[ "build-audit.json", "native-package.json", "native-notice-review.json" ].map(n => `${metadataName}/${n}`) ].sort());
      assert.equal(reviewAudit.manifest.sha256, fileHash(f.noticeManifest));
      assert.deepEqual(reviewAudit.snapshot, { version: 1,
        notice: { bytes: fs.statSync(f.noticeBody).size, sha256: fileHash(f.noticeBody) }, dependencies: { fixture: { revision: "a".repeat(40) }}});
      assert.equal(f.output(), `path=${f.cmakePath}\narchive_artifact_name=native-${platform}-application-package-${suffix}\n` +
        `archive_sha256=${fileHash(archiveFile)}\narchive_file=${archiveFile}\nmetadata_artifact_name=${metadataName}.tar\nmetadata_file=${metadataTar}\n`);
    });
  }

  test("rejects malformed platform, CI suffix, workspace and missing external pins before artifact access", t => {
    for (const [ key, value ] of [[ "NATIVE_PLATFORM", "darwin" ], [ "NATIVE_PLATFORM", "windows" ], [ "MOM_NATIVE_CI_SUFFIX", "../x" ],
      [ "ORIGINAL_HANDOFF_SHA256", "" ], [ "PACKED_BUILD_BUNDLE_SHA256", "0".repeat(63) ], [ "GITHUB_WORKSPACE", "relative" ]]) {
      const f = fixture_2(t, "win32");
      f.env[key] = value;
      assert.throws(f.preflight, /exact platform, workspace and build SHA-256 pins/);
      assert.throws(f.package, /Late native package paths, pins, platform or run identity/);
      assert.equal(f.calls.length, 0);
    }
    assert.equal(packagePlan(fixture_2(t, "win32").env)?.platform, "windows");
  });

  testCases([
    [ "rejects another CI suffix and stray incoming files before unpacking",
      [ f => { f.env.MOM_NATIVE_CI_SUFFIX = "other"; }, /incoming build bundle contents/ ],
      [ f => writeFile(path.join(f.incoming, "extra.tar"), "x"), /incoming build bundle contents/ ],
    ],
    [ "rejects an unexpected raw download member and raw byte tampering",
      [ f => writeFile(path.join(path.dirname(f.rawPath), "extra"), "not raw"), /raw executable artifact contents/, []],
      [ f => fs.appendFileSync(f.rawPath, "changed"), /raw executable/ ],
    ],
    [ "rejects extra packed-build/original members and oversized expansion before extraction",
      ...[ "packed", "original" ].map(kind => [
        f => { writeFile(path.join(f.tree[kind], "unexpected"), "x"); f.seal(); }, /missing or unexpected members/,
      ]),
      [{ expansionLimit: 1 }, /bounded expansion limit/ ],
    ],
    [ "rejects a changed bundle against its producer pin and a false original-to-packed source chain",
      [ f => { writeFile(path.join(f.tree.packed, "pack.log"), "other log\n"); f.seal({ preservePackedPin: true }); }, /packed-build bundle/ ],
      [ f => {
        editJson(path.join(f.tree.packed, "entrypoint.json"), c => { c.sourceEntrypoint.sha256 = "0".repeat(64); }, true);
        f.seal();
      }, /Packed artifact, original handoff, raw executable or retained packing evidence/, []],
    ],
    [ "pre-package audit failure blocks packaging and archive upload outputs",
      [{ api: "pre-audit" }, /fixture pre-audit rejected/, [ "package" ], true ],
    ],
    [ "package result cannot broaden its member set or skip archive audit",
      [{ api: "extra-members" }, /different bytes or members/, [ "archive-audit" ]],
      [{ api: "post-audit" }, /fixture archive audit rejected/, [], true ],
    ],
    [ "body and review manifest mutation during package generation blocks archive admission",
      ...[ "mutate-notice-body", "mutate-notice-manifest" ].map(api =>
        [{ api }, /changed during packaging/, [ "archive-audit" ], true ]),
    ],
  ], (t, ...cases) => {
    for (const args of cases) { assertPackageFails(t, ...args); }
  });

  fixtureTest("notice review drift blocks before downloads and again at the tracked body path", fixture_2, (f, t) => {
    fs.appendFileSync(f.noticeManifest, " ");
    assert.throws(f.preflight, /fixture native notice review drift/);
    assert.deepEqual(f.stages(), [ "notice-review" ]);
    assertPackageFails(t, g => { g.preflight(); fs.appendFileSync(g.noticeBody, "changed after preflight\n"); },
      /fixture native notice review drift/, [ "package", "extract" ]);
  });

  test("the CLI reports failures with the native-ci prefix", () => {
    const result = runNode("scripts/ci/package-native.js", [ "unknown" ], { env: { PATH: process.env.PATH || "" }});
    assert.equal(result.status, 1);
    assert.match(result.stderr, /^\[native-ci\] Usage: /);
  });
});

// Put the fake gh first on PATH for each script. Keep its API response and invocation log local to the case.
function releaseScript(t, script, status) {
  const temp = fs.realpathSync(tempDir(t, `mom-${script}-`)), bin = path.join(temp, "bin"), log = path.join(temp, "gh.log");
  function run(gh, context, args = []) {
    writeFile(path.join(bin, "gh"), "#!/bin/sh\n" + gh + "\n", 0o755);
    const env = { ...process.env, PATH: bin + path.delimiter + (process.env.PATH || ""), GITHUB_REPOSITORY: repoName,
        GH_FIXTURE_LOG: log, ...context },
      result = spawnSync("bash", [ path.join(repo, "scripts/ci/" + script + ".sh"), ...args ], { cwd: repo, encoding: "utf8", env });
    assert.equal(result.status, status, result.stderr);
    return result.stderr;
  }
  return { temp, log, run };
}

test.describe("release publication", { skip: process.platform !== "linux" && "bash and sha256sum" }, () => {
  function publish(t, published, status = 0, prepare = undefined) {
    const { temp, log, run } = releaseScript(t, "publish-release", status), artifacts = mkdir(path.join(temp, "artifacts")),
      answer = writeFile(path.join(temp, "assets.txt"), Array.isArray(published) ? published.map(l => l + "\n").join("") : ""),
      apiBody = { missing: "echo 'gh: Not Found (HTTP 404)' >&2; exit 1;",
        auth: "echo 'gh: Bad credentials (HTTP 401)' >&2; exit 1;" }[String(published)] || 'cat "$GH_FIXTURE_ASSETS"; exit 0;',
      tag = "v" + readJson(path.join(repo, "package.json")).version, sums = new Map();
    for (const name of [ `mom-${tag}-lin.tgz`, `mom-${tag}-win.zip` ]) {
      const platform = name.endsWith(".zip") ? "win32" : "linux", sidecar = `${sha256(name)}  ${name}\n`,
        directory = path.join(artifacts, `native-${platform}-application-package-ci`);
      writeFile(path.join(directory, name), name);
      writeFile(path.join(directory, name + ".sha256"), sidecar);
      sums.set(name, sha256(name)).set(name + ".sha256", sha256(sidecar));
    }
    prepare?.(artifacts);
    const stderr = run(`printf '%s\\037' "$@" >> "$GH_FIXTURE_LOG"\nprintf '\\n' >> "$GH_FIXTURE_LOG"\n[ "$1" = api ] && { ${apiBody} }\nexit 0`,
        { GITHUB_REF_NAME: tag, GH_FIXTURE_ASSETS: answer }, [ artifacts ]),
      calls = (fs.existsSync(log) ? fs.readFileSync(log, "utf8") : "").trim().split("\n").map(l => l.split("\u001f").filter(Boolean));
    return { calls, stderr, names: [ ...sums.keys() ], sums };
  }
  const verbs = calls => calls.map(call => call[0] === "api" ? [ "api" ] : call.slice(0, 2));

  test("a first publication creates the release with placeholder notes", t => {
    const { calls } = publish(t, "missing");
    assert.deepEqual(verbs(calls), [[ "api" ], [ "release", "create" ]]);
    assert.ok(calls[1]?.includes("--notes"));
  });

  test("a rerun uploads only the missing files and never the notes", t => {
    const { names, sums } = publish(t, []),
      { calls } = publish(t, names.slice(0, 2).map(n => `${n} sha256:${sums.get(n)}`));
    assert.deepEqual(verbs(calls), [[ "api" ], [ "release", "upload" ]]);
    assert.deepEqual(calls[1]?.slice(2).filter(a => a.startsWith("/")).map(f => path.basename(f)), names.slice(2));
    assert.ok(!calls[1]?.includes("--clobber") && !calls[1]?.includes("--notes"));
    assert.deepEqual(verbs(publish(t, names.map(n => `${n} sha256:${sums.get(n)}`)).calls), [[ "api" ]]);
  });

  test("a published file with other bytes is never replaced", t => {
    const { names } = publish(t, []);
    for (const listed of [ `${names[0]} sha256:${"0".repeat(64)}`, `${names[3]} none` ]) {
      const { calls, stderr } = publish(t, [ listed ], 1);
      assert.deepEqual(verbs(calls), [[ "api" ]]);
      assert.match(stderr, /already has mom-v.* with other bytes .*refusing to replace it/u);
    }
  });

  test("only the two archives with their package jobs' sidecars are published", t => {
    const { names } = publish(t, []), linux = path.join("native-linux-application-package-ci", names[0] || "");
    for (const change of [
      r => fs.appendFileSync(path.join(r, linux), "x"),
      r => fs.rmSync(path.join(r, linux + ".sha256")),
      r => writeFile(path.join(r, linux + ".sha256"), `${sha256("x")}  other.tgz\n`),
      r => writeFile(path.join(r, "native-linux-application-package-ci/extra"), ""),
    ]) {
      const { calls, stderr } = publish(t, [], 1, change);
      assert.deepEqual(calls, [[]], "gh is never called");
      assert.match(stderr, /Expected (one mom-v.*lin\.tgz with the SHA-256 sidecar|exactly the two archives)/u);
    }
  });

  test("a failed release query (auth, network) is not taken for a missing release", t => {
    const { calls, stderr } = publish(t, "auth", 1);
    assert.deepEqual(verbs(calls), [[ "api" ]]);
    assert.match(stderr, /Cannot query release v.*Bad credentials \(HTTP 401\)/u);
  });
});

test.describe("release build run", { skip: (process.platform !== "linux" || spawnSync("jq", [ "--version" ]).status !== 0) && "bash and jq" }, () => {
  const sha = "a".repeat(40);
  const run = (id, fields = {}) => ({ id, run_number: id, path: ".github/workflows/stability.yml", event: "workflow_dispatch",
    head_sha: sha, status: "completed", conclusion: "success", repository: { full_name: repoName }, head_repository: { full_name: repoName }, ...fields });
  function find(t, runs, status) {
    const { temp, log, run } = releaseScript(t, "release-run", status),
      answer = writeJson(path.join(temp, "runs.json"), { workflow_runs: runs }), output = writeFile(path.join(temp, "output"), ""),
      stderr = run("printf '%s\\n' \"$2\" > \"$GH_FIXTURE_LOG\"\n[ \"$1\" = api ] && [ \"$3\" = --jq ] || exit 9\nexec jq -r \"$4\" \"$GH_FIXTURE_RUNS\"",
        { GITHUB_SHA: sha, GITHUB_OUTPUT: output, GH_FIXTURE_RUNS: answer });
    assert.match(fs.readFileSync(log, "utf8"), new RegExp(`^repos/${repoName}/actions/workflows/stability\\.yml/runs\\?event=workflow_dispatch&head_sha=${sha}&`));
    return { output: fs.readFileSync(output, "utf8"), stderr };
  }

  test("the newest green dispatched build of exactly this commit and repository is chosen", t => {
    const others = [ run(20, { head_sha: "b".repeat(40) }), run(21, { event: "pull_request" }), run(22, { event: "push" }),
      run(23, { conclusion: "failure" }), run(24, { status: "in_progress", conclusion: null }), run(25, { path: ".github/workflows/x.yml" }),
      run(26, { head_repository: { full_name: "fork/repo" }}), run(27, { repository: { full_name: "fork/repo" }}) ];
    assert.equal(find(t, [ run(7), run(8, { head_branch: "topic" }), ...others ], 0).output, "run_id=8\n");
    assert.match(find(t, others, 1).stderr, /No successful dispatched Stability run of a{40}\. Dispatch the Stability workflow/);
  });
});

/** Build one same-run packing job input set: a real metadata tar in RUNNER_TEMP/incoming, the raw
 * download in RUNNER_TEMP/native-raw, and a private state root standing in for /tmp. */
function fixture_1(t, target = "linux") {
  const run = ciRun(t, target), { temp, binary, stateRoot, env, roots } = run;
  const tree = run.tree.original, output = path.join(stateRoot, roots.packed);
  const raw = writeFile(path.join(temp, "native-raw", binary), "own fixture executable");
  const save = (name, value) => writeJson(path.join(tree, name), value);
  const config = save("application-config.json", { buildOnly: true });
  save("result.json", { buildOnly: true });
  save("entrypoint.json", { configHash: fileHash(config) });
  const calls = [], spawn = packingTool(t, calls), handoff = run.handoff(raw);
  env.NATIVE_RAW_SHA256 = fileHash(raw);
  function seal() {
    const file = save("handoff.json", handoff);
    env.NATIVE_METADATA_SHA256 = run.sealTree(roots.original);
    env.NATIVE_HANDOFF_SHA256 = fileHash(file);
  }
  seal();

  const io = { stateRoot,
    ci: { admitStateMembers: realCi.admitStateMembers,
      extractState: (...args) => { calls.push({ stage: "restore" }); realCi.extractState(...args); },
      packState: (...args) => { calls.push({ stage: "seal" }); return realCi.packState(...args); } },
    prepareNativePackingTool: (dir, toolEnv) => prepareNativePackingTool(dir, toolEnv, spawn),
    packNativeEntrypoint: options => {
      calls.push({ stage: "pack", options });
      assert.equal(options.entrypointSha256, handoff.entrypointReceipt.sha256);
      assert.equal(fileHash(options.producerReceiptPath), handoff.producerReceipt.sha256);
      return { artifact: { sha256: fileHash(writeFile(path.join(output, binary), "packed fixture")) }};
    } };
  return { env, calls, handoff, save, seal, raw, temp, tree, output,
    preparePacking: () => prepareNativePackingTool(path.join(temp, "native-packing-tool"), env, spawn),
    pack: () => { packingPlan(env); packNative(env, io); } };
}

test.describe("SDK-free native packing CI handoff", { skip: (process.platform !== "linux" || process.arch !== "x64") && "Linux x64 packing host" }, () => {
  test("official packer and its source notice cohort remain independently pinned", () => {
    assert.equal(toolCatalog.version, "5.2.1");
    assert.equal(toolCatalog.archive.bytes, 664048);
    assert.equal(toolCatalog.source.bytes, 1778024);
    for (const archive of [ toolCatalog.archive, toolCatalog.source ]) {
      assert.match(archive.url, /^https:\/\/github\.com\/upx\/upx\/releases\/download\/v5\.2\.1\/upx-5\.2\.1-/);
      assert.match(archive.sha256, /^[a-f0-9]{64}$/);
    }
    assert.deepEqual(toolCatalog.source.notices.map(row => row.member),
      [ "upx-5.2.1-src/LICENSE", "upx-5.2.1-src/COPYING", "upx-5.2.1-src/vendor/lzma-sdk/LICENSE.txt" ]);
    for (const [ index, row ] of toolCatalog.source.notices.entries()) {
      assert.match(row.sha256, /^[a-f0-9]{64}$/);
      if (index < 2) { assert.equal(row.sha256, toolCatalog.notices[index]?.sha256); }
    }
  });

  for (const target of [ "linux", "win32" ]) {
    test(`${target} uses the existing packing API with the original independent pins`, t => {
      const f = fixture_1(t, target), binary = target === "win32" ? "mom.exe" : "mom",
        bundle = path.join(f.temp, `native-${target === "win32" ? "windows" : "linux"}-packed-build-${suffix}.tar`);
      f.pack();
      const packed = f.calls.find(row => row.stage === "pack")?.options;
      assertFields(packed, { target, sourceSha256: f.env.NATIVE_RAW_SHA256, output: f.output, sourcePath: path.join(f.temp, "native-raw", binary) });
      assert.deepEqual(f.calls.map(row => row.stage), [ "restore", "curl", "tar", "pack", "seal" ]);
      assert.equal(fs.readFileSync(f.env.GITHUB_OUTPUT, "utf8"),
        `executable_sha256=${fileHash(path.join(f.output, binary))}\nbuild_bundle_sha256=${fileHash(bundle)}\n`);
    });
  }

  function cachedToolTest(name, check) {
    fixtureTest(name, fixture_1, (f) => {
      f.pack();
      const count = f.calls.length;
      check({ ...f, upx: path.join(f.temp, "native-packing-tool/upx") });
      assert.equal(f.calls.length, count, "cache admission must not invoke external commands");
    });
  }

  cachedToolTest("the shared packer reuses admitted bytes without another download or extraction", f => {
    assert.equal(f.preparePacking().upx, f.upx);
  });

  cachedToolTest("changed cached packer bytes are rejected without replacement", f => {
    fs.appendFileSync(f.upx, "changed");
    assert.throws(f.preparePacking, /Pinned packing tool bytes differ/);
    assert.match(fs.readFileSync(f.upx, "utf8"), /changed$/);
  });

  cachedToolTest("partial packer caches are preserved and cannot be promoted by a retry", f => {
    fs.unlinkSync(f.upx);
    assert.throws(f.preparePacking, /unknown or incomplete/);
    assert.equal(fs.existsSync(path.join(f.temp, "native-packing-tool/upx.tar.xz")), true);
  });

  for (const [ name, key, value ] of [
    [ "the windows alias", "NATIVE_PLATFORM", "windows" ], [ "an invalid platform", "NATIVE_PLATFORM", "darwin" ],
    [ "a path-like CI suffix", "MOM_NATIVE_CI_SUFFIX", "../x" ], [ "a missing CI suffix", "MOM_NATIVE_CI_SUFFIX", "" ],
    [ "a missing SHA", "NATIVE_RAW_SHA256", "" ], [ "an uppercase SHA", "NATIVE_HANDOFF_SHA256", "A".repeat(64) ],
  ]) {
    fixtureTest(`rejects ${name} before artifact access`, fixture_1, (f) => {
      f.env[key] = value;
      assert.throws(() => packingPlan(f.env), /exact raw executable/);
      assert.throws(() => f.pack(), /exact raw executable/);
      assert.equal(f.calls.length, 0);
    });
  }

  testCases([
    [ "another CI suffix cannot admit this job's metadata bundle", f => { f.env.MOM_NATIVE_CI_SUFFIX = "other"; }, /ENOENT/ ],
    [ "tampered raw executable fails before restore or tool acquisition", f => fs.appendFileSync(f.raw, "changed"), /regular-file pin/ ],
    [ "an extra file beside the raw executable fails before restore", f => writeFile(path.join(f.temp, "native-raw/extra"), "x"), /unexpected files/ ],
    [ "extra metadata member fails before extraction", f => { writeFile(path.join(f.tree, "unexpected"), "x"); f.seal(); }, /unexpected members/ ],
    [ "a linked metadata member fails before extraction", f => {
      const receipt = path.join(f.tree, "result.json");
      fs.unlinkSync(receipt);
      fs.symlinkSync("entrypoint.json", receipt);
      f.seal();
    }, /link, special file or ambiguous member/ ],
    [ "a handoff for another target cannot select the packing platform", f => { f.handoff.target = "x86_64-pc-windows-msvc"; f.seal(); }, /does not bind/, [ "restore" ]],
    [ "changed producer bytes fail before tool acquisition", f => { f.save("result.json", { changed: true }); f.seal(); }, /regular-file pin/, [ "restore" ]],
    [ "a null nested producer pin fails before tool acquisition", f => { f.handoff.producerReceipt.sha256 = null; f.seal(); }, /regular-file pin/, [ "restore" ]],
  ], (t, mutate, pattern, stages = []) => {
    const f = fixture_1(t);
    mutate(f);
    assert.throws(f.pack, pattern);
    assert.deepEqual(f.calls.map(row => row.stage), stages);
  });

  test("the CLI reports failures with the native-ci prefix", () => {
    const result = runNode("scripts/ci/pack-native.js", [ "validate" ], { env: { PATH: process.env.PATH || "" }});
    assert.equal(result.status, 1);
    assert.match(result.stderr, /^\[native-ci\] Native packing needs/);
  });
});

test.describe("pinned packing tool acquisition", { skip: (process.platform !== "linux" || process.arch !== "x64") && "Linux x64 packing host" }, () => {
  test("a failed download leaves nothing behind and the next run acquires without manual cleanup", t => {
    const temp = fs.realpathSync(tempDir(t, "mom-packing-tool-")), calls = [];
    const output = path.join(temp, "packing-tool"), spawn = packingTool(t, calls, true);
    const prepare = () => prepareNativePackingTool(output, {}, spawn);
    assert.throws(prepare, /acquisition failed: curl/);
    assert.deepEqual(fs.readdirSync(temp), []);
    const tool = prepare();
    assert.equal(tool.upx, path.join(output, "upx"));
    assert.deepEqual(fs.readdirSync(output).sort(), [ "upx", "upx.tar.xz" ]);
    assert.deepEqual(fs.readdirSync(temp), [ "packing-tool" ]);
    assert.equal(prepare().upx, tool.upx);
    const curls = calls.filter(call => call.stage === "curl");
    assert.ok(curls.every(({ args }) => args.includes("--retry")), "curl retries transient transfer failures itself");
    assert.equal(curls.length, 2, "an admitted tool directory is reused");
  });
});

test.describe("Native release packing", () => {
  test.beforeEach(t => { t.mock.method(console, "log", () => undefined); });

  /** Synthetic command-boundary fixture only; no compiler, packer or miner is executed. */
  function fixture(t, windows = false) {
    const root = tempDir(t, "mom-pack fixture-$-");
    const source = path.join(root, windows ? "raw.exe" : "raw"), upx = writeFile(path.join(root, "packer"), "synthetic build tool, never executed");
    const output = path.join(root, "output");
    // The transport fixture has a sealed page map and one read-only OS import.
    const image = windows ? fs.readFileSync(releaseCandidate(t, "win32", { transport: true }).executable) : elfExecutable(4096);
    writeFile(source, image);
    const options = { source, output, upx, upxSha256: fileHash(upx) }, calls = [];
    const state = { failure: "", signal: false, error: false, corrupt: false, changeSource: false, changeTool: false, removeLog: "", failureLog: "" };
    function spawn(command, args, settings) {
      calls.push({ command, args, timeout: settings.timeout });
      const stage = args.includes("--best") ? "pack" : args.includes("-t") ? "integrity" : "restore", log = settings.stdio?.[1];
      if (state.failure === stage) {
        if (typeof log === "number") { fs.writeSync(log, state.failureLog); }
        return { status: state.signal || state.error ? null : 1, signal: state.signal ? "SIGTERM" : null, error: state.error ? new Error("fixture timeout") : undefined };
      }
      if (typeof log === "number") { fs.writeSync(log, stage + " fixture output\n"); }
      if (stage !== "integrity") {
        const destination = args[args.indexOf("-o") + 1], input = args.at(-1);
        assert.ok(destination && input); fs.copyFileSync(input, destination);
        if (stage === "restore" && state.corrupt) {
          const data = fs.readFileSync(destination), idx = data.length > 4200 ? 4200 : 100;
          data[idx] = (data[idx] || 0) ^ 1; fs.writeFileSync(destination, data);
        }
      }
      if (stage === "restore" && state.removeLog) { fs.unlinkSync(path.join(output, state.removeLog + ".log")); }
      if (stage === "restore" && state.changeSource) { fs.appendFileSync(source, "changed"); }
      if (stage === "restore" && state.changeTool) { fs.appendFileSync(upx, "changed"); }
      return { status: 0, signal: null };
    }
    return { root, options, calls, state, run: () => packNativeRelease(options, spawn) };
  }

  function editPe(f, mutate) {
    const data = fs.readFileSync(f.options.source); mutate(data, nativePeFixture().optional);
    fs.writeFileSync(f.options.source, data); return data;
  }

  test.describe("Native release packing admission", () => {
    test("rejects relative, control-char, malformed, missing, directory, truncated, unsealed, and overflowing inputs before commands", t => {
      for (const [ windows, setup, match ] of [
        [ false, f => { f.options.source = "relative"; }, /absolute/ ],
        [ false, f => { f.options.upx += "\n"; }, /absolute/ ],
        [ false, f => { f.options.upxSha256 = ""; }, /explicit/ ],
        [ false, f => fs.appendFileSync(f.options.upx, "changed"), /tool hash/ ],
        [ false, f => fs.unlinkSync(f.options.source), /ENOENT/ ],
        [ false, f => { f.options.source = f.root; }, /regular file/ ],
        [ false, f => fs.writeFileSync(f.options.source, "ELF"), /Truncated/ ],
        [ false, f => fs.writeFileSync(f.options.source, "not an executable"), /Unsupported/ ],
        [ true, f => fs.writeFileSync(f.options.source, nativePeFixture().bytes), /map/ ],
        [ true, f => editPe(f, (d, opt) => d.writeUInt32LE(0xffffffff, opt + 8)), /UPX workspace/ ],
        [ true, f => editPe(f, (d, opt) => {
          d.writeUInt32LE(0x30000000 - 16384 - 5 * 1024 + 1, opt + 8);
          for (const index of [ 1, 11, 12, 13, 5 ]) { d.writeUInt32LE(1024, opt + 112 + index * 8 + 4); }
        }), /UPX workspace 805306369/ ],
      ]) {
        const f = fixture(t, windows); setup(f);
        assert.throws(f.run, match); assert.equal(f.calls.length, 0); assert.ok(!fs.existsSync(f.options.output));
      }
      const keepFix = fixture(t), keep = writeFile(path.join(keepFix.options.output, "keep"), "keep");
      assert.throws(keepFix.run, /new output/); assert.equal(fs.readFileSync(keep, "utf8"), "keep"); assert.equal(keepFix.calls.length, 0);

      const badMap = fixture(t, true), data = editPe(badMap, d => { d[12328] = (d[12328] || 0) ^ 1; });
      assert.throws(badMap.run, /map/); assert.equal(badMap.calls.length, 0); assert.ok(data.equals(fs.readFileSync(badMap.options.source)));

      const overflow = fixture(t, true); editPe(overflow, (d, opt) => d.writeUInt32LE(0x30000000 - 16384 - 40 + 1, opt + 8));
      const before = fileHash(overflow.options.source);
      assert.throws(overflow.run, /UPX workspace.*805306369.*805306368/);
      assert.equal(overflow.calls.length, 0); assert.ok(!fs.existsSync(overflow.options.output)); assert.equal(fileHash(overflow.options.source), before);

      const exact = fixture(t, true); editPe(exact, (d, opt) => d.writeUInt32LE(0x30000000 - 16384 - 40, opt + 8));
      assert.equal(exact.run().buildOnly, true); assert.equal(exact.calls.length, 3);
    });
  });

  test.describe("Native release packing command and payload boundaries", () => {
    test("Linux uses maximum LZMA effort with a fixed dictionary, exact restoration and literal paths only", t => {
      const f = fixture(t), r = f.run(); assert.equal(f.calls.length, 3);
      assert.deepEqual(f.calls[0]?.args, [ "--no-env", "--best", "--lzma", "--crp-lzma-ds=134217728", "--exact", "--no-progress", "-o", r.artifact.path, f.options.source ]);
      assert.deepEqual(f.calls.map(c => c.timeout), [ 1200000, 60000, 120000 ]);
      assert.deepEqual(f.calls[1]?.args, [ "--no-env", "-t", r.artifact.path ]);
      assert.deepEqual(f.calls[2]?.args, [ "--no-env", "-d", "-o", path.join(f.options.output, "restored"), r.artifact.path ]);
      assert.ok(f.calls.every(c => c.command === f.options.upx));
    });
    test("Windows retains relocations and exports and audits every initialized payload", t => {
      const f = fixture(t, true), r = f.run();
      assert.deepEqual(f.calls[0]?.args.slice(0, 7), [ "--no-env", "--best", "--lzma", "--crp-lzma-ds=134217728", "--strip-relocs=0", "--compress-exports=0", "--no-progress" ]);
      assert.ok(r.artifact.path.endsWith("mom.exe") && "payloads" in r.payloadAudit); assert.equal(r.restoredSha256, r.source.sha256);
    });
    test("the raw source is retained and receipts do not claim runtime or publication qualification", t => {
      const f = fixture(t), before = fileHash(f.options.source), r = f.run();
      assert.equal(fileHash(f.options.source), before); assert.equal(r.buildOnly, true); assert.equal(r.publicationQualified, false);
      assert.equal(r.source.sha256, before); assert.equal(r.artifact.sha256, fileHash(r.artifact.path)); assert.equal(r.tool.sha256, f.options.upxSha256);
      assert.equal(readJson(path.join(f.options.output, "result.json")).artifact.sha256, r.artifact.sha256);
      assert.deepEqual(r.logs, Object.fromEntries([ "pack", "integrity", "restore" ].map(stage => {
        const file = path.join(f.options.output, stage + ".log"); return [ stage, { path: file, sha256: fileHash(file) }];
      })));
      assert.match(r.scope, /no miner execution/);
    });
    for (const windows of [ false, true ]) {
      test((windows ? "Windows" : "Linux") + " successful packing discards only its verified round-trip copy", t => {
        const f = fixture(t, windows), r = f.run();
        assert.ok(fs.existsSync(f.options.source) && fs.existsSync(r.artifact.path));
        assert.ok(!fs.existsSync(path.join(f.options.output, windows ? "restored.exe" : "restored")));
        for (const name of [ "pack.log", "integrity.log", "restore.log", "result.json" ]) { assert.ok(fs.existsSync(path.join(f.options.output, name))); }
      });
    }
    test("failure messages contain a bounded diagnostic tail while preserving the full log", t => {
      const f = fixture(t); f.state.failure = "pack"; f.state.failureLog = "discarded-prefix" + "x".repeat(20000) + "CantPackException: file not executable\n";
      assert.throws(f.run, error => error instanceof Error && /exit 1, signal none/.test(error.message) &&
        /CantPackException: file not executable/.test(error.message) && !error.message.includes("discarded-prefix") && error.message.length < 17000);
      assert.equal(fs.readFileSync(path.join(f.options.output, "pack.log"), "utf8"), f.state.failureLog);
      assert.ok(!fs.existsSync(path.join(f.options.output, "result.json")));
    });
    testRows("stage failures, missing logs, corrupted restores, signals, timeouts, and raced inputs never publish a receipt", () => [
      [ false, { corrupt: true }, /exact original bytes/, f => assert.ok(fs.existsSync(path.join(f.options.output, "restored"))) ],
      [ false, { removeLog: "integrity" }, /Missing native packing stage log: integrity/ ],
      ...[[ "pack", 1 ], [ "integrity", 2 ], [ "restore", 3 ]].map(([ s, n ]) => [
        false, { failure: s }, /stage failed/, f => assert.ok(f.calls.length === n && fs.existsSync(path.join(f.options.output, s + ".log"))),
      ]),
      [ false, { failure: "pack", signal: true }, /signal SIGTERM/, f => assert.equal(f.calls.length, 1) ],
      [ false, { failure: "pack", error: true }, /stage failed/, f => assert.equal(f.calls.length, 1) ],
      [ true, { corrupt: true }, /payload/ ],
      [ false, { changeSource: true }, /inputs changed/ ],
      [ false, { changeTool: true }, /inputs changed/ ],
    ], ([ windows, patch, match, extra ], t) => {
      const f = fixture(t, windows); Object.assign(f.state, patch);
      assert.throws(f.run, match); assert.ok(!fs.existsSync(path.join(f.options.output, "result.json")));
      if (extra) { extra(f); }
    });
  });
});
