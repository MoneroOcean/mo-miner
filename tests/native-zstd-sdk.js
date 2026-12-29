"use strict";

const {
  sdkReceipt, test, assert, fs, path, assertFields, assertIncludes, assertProperties, assertRows, assertThrowsEach,
  directoryTest, expectRun, fixtureTest, fixtureTests, mkdir, rejectChanges, spawnSync, suiteFixture, tempDir,
  testRejections, testThrows, writeArchive, writeArtifacts, writeFile, writeFiles,
} = require("./common/host-test");
const { linuxSysrootRecord, linuxSysrootReceiptSha256, linuxSysrootRelease } = require("../scripts/native-linux-sysroot");
const { fileHash, scriptIdentity } = require("../scripts/build-source-inputs");
const zstd = require("../scripts/build-native-zstd");
const libdrm = require("../scripts/build-native-libdrm");
const openmp = require("../scripts/build-native-openmp-sdk");
const io = require("../scripts/build-native-io");
const openssl = require("../scripts/build-native-openssl");
const hermes = require("../scripts/build-native-hermes");
const { nativeSdkEnvironment } = require("../scripts/build-environment");

const sysroot = linuxSysrootRecord({ receiptSha256: linuxSysrootReceiptSha256 });
const linuxX64Only = { skip: process.platform !== "linux" || process.arch !== "x64" };
const linuxOnly = { skip: process.platform !== "linux" };
const nonWindows = { skip: process.platform === "win32" };
const zstdBase = "zstd-" + zstd.zstdPin.version;
const zstdTools = { ar: "/tools/ar", cc: "/tools/icx", make: "/tools/make", mkdir: "/tools/mkdir", tar: "/tools/tar" };

function zstdArchiveFixture() {
  const members = [
    [ zstdBase + "/", "d" ], [ zstdBase + "/LICENSE", "-" ], [ zstdBase + "/COPYING", "-" ], [ zstdBase + "/lib/", "d" ],
    [ zstdBase + "/lib/Makefile", "-" ], [ zstdBase + "/lib/libzstd.mk", "-" ], [ zstdBase + "/lib/zstd.h", "-" ],
    [ zstdBase + "/lib/zstd_errors.h", "-" ], [ zstdBase + "/lib/zdict.h", "-" ],
    [ zstdBase + "/tests/cli-tests/bin/unzstd", "l" ], [ zstdBase + "/tests/cli-tests/bin/zstdcat", "l" ],
  ];
  return {
    listing: members.map(([ name ]) => name).join("\n") + "\n",
    verbose: members.map(([ name, kind ]) => `${kind === "d" ? "drwxr-xr-x" : kind === "l" ? "lrwxrwxrwx" : "-rw-r--r--"} user/group 1 2025-01-01 00:00 ${name}${kind === "l" ? " -> zstd" : ""}`).join("\n") + "\n",
  };
}

function zstdSdkFixture(t) {
  const root = tempDir(t, "mom-native-zstd-"), source = path.join(root, "source");
  writeFiles(source, { LICENSE: "BSD-style notice fixture\n", COPYING: "GPLv2 notice fixture\n",
    ...Object.fromEntries([ "Makefile", "libzstd.mk", "zstd.h", "zstd_errors.h", "zdict.h" ].map((n) => [ "lib/" + n, `pinned source fixture: ${n}\n` ])) });
  const library = writeArchive(path.join(root, "lib/libzstd.a")), buildArchive = writeArchive(path.join(root, "build/static/libzstd.a"));
  const inputRoot = path.join(root, "original-inputs"), archivePath = writeFile(path.join(inputRoot, "zstd-1.5.7.tar.gz"), "tiny archive fixture, not the pinned release\n");
  const tools = Object.fromEntries(zstd.toolNames.map((name) => {
    const file = writeFile(path.join(inputRoot, name), `tool fixture: ${name}\n`, 0o755);
    return [ name, { path: file, sha256: fileHash(file) }];
  }));
  const sourceState = zstd.sourceInventory(source);
  const plan = zstd.zstdSdkPlan(root, archivePath, Object.fromEntries(Object.entries(tools).map(([ k, v ]) => [ k, v.path ])), 2, "linux");
  return sdkReceipt(root, {
    version: 1, zstdVersion: zstd.zstdPin.version, platform: "linux", target: "x86_64-linux-gnu",
    archive: { path: archivePath, sha256: zstd.zstdPin.sha256, bytes: fs.statSync(archivePath).size, members: 11 },
    source: { files: sourceState.count, bytes: sourceState.bytes, sha256: sourceState.sha256,
      notices: { LICENSE: { path: "source/LICENSE", sha256: fileHash(path.join(source, "LICENSE")) }, COPYING: { path: "source/COPYING", sha256: fileHash(path.join(source, "COPYING")) }}},
    config: { sha256: "b".repeat(64) }, tools, compiler: { version: "Intel(R) oneAPI DPC++/C++ Compiler 2026.2.0" }, recipe: zstd.zstdBuildRecipe(),
    plan: { jobs: plan.jobs, buildCommand: plan.buildCommand, target: plan.buildArchive, staticMode: plan.staticMode },
    buildOutput: { path: "build/static/libzstd.a", sha256: fileHash(buildArchive), bytes: fs.statSync(buildArchive).size },
    install: { path: "lib/libzstd.a", sha256: fileHash(library), bytes: fs.statSync(library).size },
    artifacts: { "lib/libzstd.a": fileHash(library) }, sysroot, buildOnly: true, executed: false, publicationQualified: false,
    scope: "Build-only static multithreaded libzstd 1.5.7 archive; no CLI, tests, shared library or release qualification.",
  });
}

test.describe("Pinned static zstd source production and admission", linuxX64Only, () => {
  test("pins 1.5.7 static multithreaded build, rejects invalid plans/archives, and guards output creation", (t) => {
    assert.deepEqual(zstd.zstdPin, { version: "1.5.7", sha256: "eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3" });
    assert.ok(Object.isFrozen(zstd.zstdPin));
    for (const jobs of [ 1, 2, 16 ]) {
      const plan = zstd.zstdSdkPlan("/new/zstd", "/source/zstd-1.5.7.tar.gz", zstdTools, jobs, "linux");
      assertFields(plan, { target: "x86_64-linux-gnu", staticMode: "ZSTD_MULTITHREAD", jobs });
      assert.equal(plan.buildCommand[0], zstdTools.make);
      assertIncludes(plan.buildCommand, [ "CC=" + zstdTools.cc, "AR=" + zstdTools.ar, "CPPFLAGS=-DZSTD_MULTITHREAD" ]);
      assert.deepEqual(plan.buildCommand.slice(-1), [ "/new/zstd/build/static/libzstd.a" ]);
      assert.equal(plan.buildCommand.some((arg) => /(?:install|test|cli|shared)/i.test(arg)), false);
      assert.deepEqual(plan.extractCommand.slice(-3), [ zstdBase + "/lib", zstdBase + "/LICENSE", zstdBase + "/COPYING" ]);
    }
    const plan = (output, tools, jobs, platform = "linux") => zstd.zstdSdkPlan(output, "/src/zstd.tar.gz", tools, jobs, platform);
    assertThrowsEach((jobs) => plan("/new/zstd", zstdTools, jobs), [ 0, 17, 1.5, NaN, Infinity ], /jobs/);
    assertThrowsEach((out) => plan(out, zstdTools, 2), [ "relative", "/new/bad path", "/new/$PATH", "/new/line\nbreak" ], /absolute paths/);
    assert.throws(() => plan("/new/zstd", zstdTools, 2, "win32"), /Linux/);
    const { tar: _tar, ...missing } = zstdTools;
    assertThrowsEach((tools) => plan("/new/zstd", tools, 2), [{ ...zstdTools, cc: "icx" }, missing ], /explicit absolute/);

    const good = zstdArchiveFixture(); assert.equal(zstd.validateArchive(good.listing, good.verbose), 11);
    assertThrowsEach(([ listing, verbose ]) => zstd.validateArchive(listing, verbose), [
      [[ good.listing, good.verbose.replace("user/group 1 2025-01-01 00:00 " + zstdBase + "/lib/Makefile", "user/group 16777217 2025-01-01 00:00 " + zstdBase + "/lib/Makefile") ], /extraction bounds/ ],
      [[ good.listing + zstdBase + "/tests/large-fixture\n", good.verbose + "-rw-r--r-- user/group 67108865 2025-01-01 00:00 " + zstdBase + "/tests/large-fixture\n" ], /expansion bound/ ],
      [[ good.listing + zstdBase + "/../../escape\n", good.verbose + "-rw-r--r-- user/group 1 2025-01-01 00:00 escape\n" ], /archive|member|link|sources/i ],
      [[ good.listing.replace(zstdBase + "/LICENSE\n", ""), good.verbose.replace(/-rw-r--r-- user\/group 1 2025-01-01 00:00 zstd-1\.5\.7\/LICENSE\n/, "") ], /archive|member|link|sources/i ],
      [[ good.listing, good.verbose.replace(" -> zstd\n", " -> ../../outside\n") ], /archive|member|link|sources/i ],
      [[ good.listing.replace("zstd-1.5.7/", "other/"), good.verbose ], /archive|member|link|sources/i ],
      [[ good.listing, good.verbose.replace("lrwxrwxrwx", "hrw-r--r--") ], /archive|member|link|sources/i ],
    ]);

    const root = tempDir(t, "mom-native-zstd-"), output = path.join(root, "new-sdk");
    const config = { version: 1, jobs: 2, tools: writeFiles(root, zstd.toolNames.map((n) => [ n, "#!/bin/sh\nexit 0\n", 0o755 ])) };
    assertThrowsEach(([ arc, env ]) => { try { return zstd.buildNativeZstd(arc, output, config, env); } finally { assert.equal(fs.existsSync(output), false); } }, [
      [[ "/missing.tar.gz", {}], /MOM_AOT_BUILD_ONLY=1/ ],
      [[ "relative.tar.gz", { MOM_AOT_BUILD_ONLY: "1" }], /absolute/ ],
      [[ writeFile(path.join(root, "wrong.tar.gz"), "not the pinned release"), { MOM_AOT_BUILD_ONLY: "1" }], /SHA256/ ],
    ]);
  });

  fixtureTest("binds output/staged archives, source inventory, notices, tools, and recipe preflight", zstdSdkFixture, (f, t) => {
    assert.deepEqual(zstd.verifyZstdOutputs(f.root, f.record.buildOutput, f.record.install, f.record.artifacts), { [f.record.install.path]: f.record.install.sha256 });
    assert.deepEqual(zstd.readStagedArchive(f.root), f.record.install);
    const changed = zstdSdkFixture(t); fs.appendFileSync(path.join(changed.root, "build/static/libzstd.a"), "changed");
    assert.throws(() => zstd.verifyZstdOutputs(changed.root, changed.record.buildOutput, changed.record.install, changed.record.artifacts), /build\/install identity differs|build archive changed/);
    const extra = zstdSdkFixture(t); fs.writeFileSync(path.join(extra.root, "lib/libzstd.so"), "not admitted");
    assert.throws(() => zstd.readStagedArchive(extra.root), /unexpected staged members/);

    const initial = zstd.sourceInventory(path.join(f.root, "source")).sha256;
    for (const mutate of [
      (src) => fs.appendFileSync(path.join(src, "LICENSE"), "changed\n"),
      (src) => fs.writeFileSync(path.join(src, "lib/shadow.c"), "extra\n"),
      (src) => fs.mkdirSync(path.join(src, "lib/empty")),
    ]) { const src = path.join(zstdSdkFixture(t).root, "source"); mutate(src); assert.notEqual(zstd.sourceInventory(src).sha256, initial); }
    const linked = zstdSdkFixture(t);
    fs.symlinkSync(writeFile(path.join(linked.root, "outside"), "outside"), path.join(linked.root, "source/lib/linked.c"));
    assert.throws(() => zstd.sourceInventory(path.join(linked.root, "source")), /bounded regular-file tree/);

    const source = path.join(f.root, "source"), license = path.join(source, "LICENSE"), copying = path.join(source, "COPYING");
    assert.deepEqual(zstd.nativeZstdNoticeInputs(source, f.record.source.notices), [
      { component: "zstd LICENSE", path: license, sha256: fileHash(license) }, { component: "zstd COPYING", path: copying, sha256: fileHash(copying) },
    ]);
    fs.appendFileSync(license, "changed\n");
    assert.throws(() => zstd.nativeZstdNoticeInputs(source, f.record.source.notices), /source notice changed: LICENSE/);
    assert.throws(() => zstd.verifyZstdArchiveInput(f.record.archive), /Original pinned zstd archive changed/);
    assert.throws(() => zstd.nativeZstdInputs(f.root), /Original pinned zstd archive changed/);
    fs.appendFileSync(f.record.tools["cc"].path, "changed\n");
    assert.throws(() => zstd.verifyZstdTools(f.record.tools), /tool changed: cc/);
    const staleTool = zstdSdkFixture(t); fs.appendFileSync(staleTool.record.tools["cc"].path, "changed\n");
    assert.throws(() => zstd.nativeZstdInputs(staleTool.root), /tool changed: cc/);
    const recipe = zstd.zstdBuildRecipe(); zstd.verifyZstdRecipe(recipe);
    recipe.graph["scripts/build-native-zstd.js"] = "0".repeat(64);
    assert.throws(() => zstd.verifyZstdRecipe(recipe), /source inputs are stale or missing/);
    const mutated = zstdSdkFixture(t); mutated.record.zstdVersion = "1.5.6"; mutated.save();
    assert.throws(() => zstd.nativeZstdInputs(mutated.root), /Invalid static zstd SDK receipt/);
  });
});

const libdrmTools = { cc: "/intel/bin/icx", meson: "/usr/bin/meson", ninja: "/usr/bin/ninja", tar: "/usr/bin/tar" };
function libdrmFixture(t) {
  const root = fs.realpathSync(tempDir(t, "mom-libdrm-sdk-"));
  const files = writeArtifacts(path.join(root, "sdk"), { "lib/libdrm.a": "!<arch>\n", "lib/libdrm_amdgpu.a": "!<arch>\n",
    "lib/pkgconfig/libdrm.pc": "Name: libdrm\n", "lib/pkgconfig/libdrm_amdgpu.pc": "Name: libdrm_amdgpu\n",
    "include/xf86drm.h": "drm", "include/libdrm/amdgpu.h": "amdgpu", "include/libdrm/amdgpu_drm.h": "uapi" });
  return sdkReceipt(root, { version: 1, libdrmVersion: libdrm.libdrmPin.version,
    archive: { path: "/fetch/" + libdrm.libdrmPin.fileName, sha256: libdrm.libdrmPin.sha256, bytes: libdrm.libdrmPin.bytes },
    amdgpuIds: "/usr/share/libdrm/amdgpu.ids", sysroot, files, buildOnly: true, executed: false, publicationQualified: false });
}

test.describe("Static libdrm SDK producer", linuxOnly, () => {
  fixtureTest("pins sysroot mirror release, validates explicit icx tools, and enforces installed/glibc/build-only admission", libdrmFixture, (f) => {
    assert.equal(libdrm.libdrmPin.url, linuxSysrootRelease + libdrm.libdrmPin.fileName);
    const plan = libdrm.libdrmSdkPlan("/out", "/fetch/" + libdrm.libdrmPin.fileName, libdrmTools, 4);
    assert.deepEqual(plan.compile, [ libdrmTools.ninja, "-C", "/out/build", "-j", "4" ]);
    assertIncludes(plan.setup, [ "-Ddefault_library=static", "-Damdgpu=enabled", "-Dintel=disabled", "-Dradeon=disabled", "-Dtests=false", "-Dudev=false", "--prefix=/out/sdk", "--datadir=/usr/share" ]);
    assert.deepEqual(plan.install.slice(-2), [ "--tags", "devel" ]);
    assertThrowsEach(([ out, tools, jobs ]) => libdrm.libdrmSdkPlan(out, "/fetch/a.tar.xz", tools, jobs), [
      [[ "/out", { ...libdrmTools, cc: "/usr/bin/gcc" }, 2 ], /icx, meson, ninja and tar/ ],
      [[ "/out", { ...libdrmTools, meson: "meson" }, 2 ], /icx, meson, ninja and tar/ ],
      [[ "/out; rm", libdrmTools, 2 ], /literal absolute paths/ ], [[ "/out", libdrmTools, 17 ], /jobs in 1\.\.16/ ],
    ]);
    assertFields(libdrm.nativeLibdrmInputs(f.root), { drm: path.join(f.root, "sdk/lib/libdrm.a"), pkgConfigDir: path.join(f.root, "sdk/lib/pkgconfig") });
    assert.throws(() => libdrm.buildNativeLibdrm("/fetch/a.tar.xz", path.join(f.root, "new"), libdrmTools, {}), /MOM_AOT_BUILD_ONLY=1/);
    assert.throws(() => libdrm.buildNativeLibdrm("/fetch/a.tar.xz", f.root, libdrmTools, { MOM_AOT_BUILD_ONLY: "1" }), /new canonical directory/);
  });

  rejectChanges(libdrmFixture, (f) => libdrm.nativeLibdrmInputs(f.root), [
    [ "changed installed files are rejected", /installed files differ/, (f) => fs.appendFileSync(path.join(f.root, "sdk/include/xf86drm.h"), "changed") ],
    [ "an SDK built against another glibc is not admitted", /libdrm SDK was not built against the pinned glibc 2\.31 sysroot/,
      (f) => { f.record.sysroot = { baseline: "2.31", receiptSha256: "0".repeat(64) }; f.save(); } ],
  ]);
});

const openmpTools = { cc: "/opt/intel/oneapi/compiler/2026.2/bin/icx", cmake: "/usr/bin/cmake",
  cxx: "/opt/intel/oneapi/compiler/2026.2/bin/icpx", ninja: "/usr/bin/ninja", readelf: "/usr/bin/readelf", tar: "/usr/bin/tar" };
const openmpInputArchive = "/input/" + openmp.archiveName;
const openmpRootTest = fixtureTests({}, (t) => tempDir(t, "mom-native-openmp-"));
function openmpSourceFixture(root) {
  const source = path.join(root, "source");
  writeFiles(source, { "cmake/modules/FindLLVM.cmake": "cmake fixture\n", "openmp/CMakeLists.txt": "openmp fixture\n",
    "openmp/LICENSE.TXT": "LLVM OpenMP license fixture\n", "openmp/runtime/src/omp.h": "header fixture\n" });
  return source;
}

test.describe("Pinned static LLVM OpenMP source SDK", linuxX64Only, () => {
  test("recipe, plan, environment, tool maps, and LLVM member catalog enforce static host-only constraints", () => {
    const recipe = openmp.openmpBuildRecipe();
    assert.equal(Object.hasOwn(recipe.graph, "scripts/fetch-native-sdk-sources.js"), false);
    assertRows([ "scripts/build-native-openmp-sdk.js", "scripts/native-llvm-sdk.js", "scripts/build-source-inputs.js" ],
      (file) => assert.equal(recipe.graph[file], scriptIdentity(path.resolve(__dirname, "..", file))));
    assert.equal(openmp.archiveName, "llvm-project-21.1.8.src.tar.xz");
    assert.equal(openmp.archiveSha256, "4633a23617fa31a3ea51242586ea7fb1da7140e426bd62fc164261fe036aa142");
    assert.deepEqual(openmp.toolNames, [ "cc", "cmake", "cxx", "ninja", "readelf", "tar" ]);

    const plan = openmp.openmpSdkPlan(openmpInputArchive, "/tmp/openmp sdk", openmpTools, 2, "linux");
    assert.deepEqual(plan.extract.slice(-2), [ "llvm-project-21.1.8.src/openmp/", "llvm-project-21.1.8.src/cmake/" ]);
    const prefixMap = '-ffile-prefix-map="/tmp/openmp sdk=/mom/openmp-sdk"', compileFlags = "-fno-builtin -ffunction-sections -fdata-sections " + prefixMap;
    assertIncludes(plan.configure, [
      "-DLIBOMP_ENABLE_SHARED=OFF", "-DOPENMP_ENABLE_LIBOMPTARGET=OFF", "-DOPENMP_ENABLE_OMPT_TOOLS=OFF", "-DBUILD_TESTING=OFF",
      "-DLIBOMP_USE_QUAD_PRECISION=ON", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DCMAKE_C_FLAGS=" + compileFlags,
      "-DCMAKE_CXX_FLAGS=" + compileFlags, "-DCMAKE_ASM_FLAGS=" + prefixMap, "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF", "-DCMAKE_MAKE_PROGRAM=/usr/bin/ninja",
    ]);
    assert.deepEqual(plan.buildCommand.slice(-5), [ "--target", "omp", "--parallel", "2", "--verbose" ]);
    assertIncludes(plan.smokeCompile, [ "-ffreestanding", "-fno-builtin", "-ffunction-sections", "-fdata-sections", "-fopenmp" ]);
    assertIncludes(plan.smokeLink, [ "-no-intel-lib", "-Wl,--gc-sections" ], [ "-fopenmp" ]);
    assert.deepEqual(plan.smokeRun, [ plan.smokeBinary ]);
    assertFields(plan.cache, { LIBOMP_ENABLE_SHARED: "OFF", LIBOMP_USE_QUAD_PRECISION: "ON", OPENMP_ENABLE_LIBOMPTARGET: "OFF",
      CMAKE_C_FLAGS: compileFlags, CMAKE_CXX_FLAGS: compileFlags, CMAKE_ASM_FLAGS: prefixMap });
    assert.deepEqual(plan.sourceEnvironment, { PYTHONDONTWRITEBYTECODE: "1" });
    assert.equal(plan.configure.some((arg) => /CMAKE_(?:C|CXX)_FLAGS=.*-ffreestanding/.test(arg)), false);
    assertThrowsEach((args) => openmp.openmpSdkPlan(...args), [
      [[ "/input/other.tar.xz", "/tmp/openmp", openmpTools ], /pinned LLVM/ ], [[ openmpInputArchive, "relative", openmpTools ], /canonical Linux/ ],
      [[ openmpInputArchive, "/tmp/map=ambiguous", openmpTools ], /canonical Linux/ ], [[ openmpInputArchive, "/tmp/openmp", openmpTools, 3 ], /two or four jobs/ ],
      [[ openmpInputArchive, "/tmp/openmp", openmpTools, 2, "win32" ], /canonical Linux/ ],
    ]);
    assertFields(openmp.openmpSdkEnvironment({ PATH: "/usr/bin", PYTHONDONTWRITEBYTECODE: "0", PYTHONPATH: "/tmp/injected" }),
      { PYTHONDONTWRITEBYTECODE: "1", PYTHONPATH: undefined, PATH: "/usr/bin" });

    const identity = openmp.toolRecord((n) => ({ path: "/tools/" + n, sha256: "a".repeat(64) }));
    const versions = openmp.toolRecord((n) => ({ firstLine: n, outputSha256: "b".repeat(64) }));
    const receipt = JSON.parse(JSON.stringify({ identity, versions }));
    for (const [ record, parsed ] of [[ identity, receipt.identity ], [ versions, receipt.versions ]]) {
      assert.deepEqual(Object.keys(record), openmp.toolNames); assert.equal(Object.getPrototypeOf(record), Object.prototype); assert.deepEqual(parsed, record);
    }
    assert.notDeepStrictEqual(Object.assign(Object.create(null), identity), receipt.identity);
    assert.doesNotThrow(() => openmp.validateTools(openmpTools));
    assertThrowsEach(openmp.validateTools, [
      [{ ...openmpTools, compiler: "/opt/icx" }, /exact explicit/ ], [{ ...openmpTools, cc: "icx" }, /explicit Linux tool set|canonical/ ],
      [{ ...openmpTools, cc: "/opt/intel/oneapi/compiler/2025.0/bin/icx" }, /Intel 2026.2/ ],
      [{ ...openmpTools, readelf: "/tmp/readelf" }, /canonical/ ], [{ ...openmpTools, tar: "/tmp/tar" }, /canonical/ ],
    ]);

    const pfx = "llvm-project-21.1.8.src";
    const listing = [ pfx + "/", pfx + "/openmp/", pfx + "/openmp/CMakeLists.txt", pfx + "/cmake/", pfx + "/cmake/modules/", pfx + "/cmake/modules/FindLLVM.cmake" ].join("\n") + "\n";
    const catalog = openmp.validateOpenmpArchiveListing(listing);
    assertFields(catalog, { members: 6, selectedMembers: 5 });
    assert.ok(/^[0-9a-f]{64}$/.test(catalog.sha256) && /^[0-9a-f]{64}$/.test(catalog.selectedSha256));
    assertThrowsEach(openmp.validateOpenmpArchiveListing, [
      listing.replace(`${pfx}/cmake/\n`, ""), `${listing}${pfx}/openmp/../../outside\n`,
      `${listing}${pfx}/openmp/CMakeLists.txt\n`, listing.replace(`${pfx}/openmp/`, "other/openmp/"),
    ], /archive|member|root/i);
  });

  openmpRootTest("source inventory binds contents, membership, safe symlink text, and exact OpenMP license", (root, t) => {
    const source = openmpSourceFixture(root), before = openmp.sourceInventory(source);
    assertProperties(before, { count: 4, entries: 7, bytes: 72 });
    const expected = { path: "source", files: before.count, entries: before.entries, bytes: before.bytes, sha256: before.sha256 };
    assert.deepEqual(before.license, { path: "source/openmp/LICENSE.TXT", sha256: fileHash(path.join(source, "openmp/LICENSE.TXT")), bytes: 28 });
    assert.deepEqual(openmp.verifyOpenmpSourceInventory(source, expected).license, before.license);
    assert.deepEqual(openmp.verifyOpenmpNoticeInput(root, before.license), { file: path.join(root, before.license.path), notice: before.license });

    fs.appendFileSync(path.join(source, "openmp/CMakeLists.txt"), "changed\n");
    assert.notEqual(openmp.sourceInventory(source).sha256, before.sha256);
    fs.appendFileSync(path.join(source, "openmp/LICENSE.TXT"), "changed\n");
    assert.throws(() => openmp.verifyOpenmpSourceInventory(source, expected), /membership or bytes changed/);
    assert.throws(() => openmp.verifyOpenmpNoticeInput(root, before.license), /source license changed/);

    const linked = openmpSourceFixture(path.join(root, "linked")), escape = path.join(linked, "openmp/runtime/src/escape");
    fs.symlinkSync(path.relative(path.dirname(escape), writeFile(path.join(root, "outside"), "outside\n")), escape);
    assert.throws(() => openmp.sourceInventory(linked), /unsafe symlink/);
    const extra = openmpSourceFixture(path.join(root, "extra")); writeFile(path.join(extra, "unselected.txt"), "extra\n");
    assert.throws(() => openmp.sourceInventory(extra), /only the selected/);
    const bytecode = openmpSourceFixture(path.join(root, "bytecode")), beforeBytecode = openmp.sourceInventory(bytecode);
    writeFile(path.join(bytecode, "openmp/runtime/tools/__pycache__/libomputils.cpython-312.pyc"), "unexpected bytecode");
    const afterBytecode = openmp.sourceInventory(bytecode);
    assert.ok(afterBytecode.sha256 !== beforeBytecode.sha256 && afterBytecode.entries > beforeBytecode.entries);

    for (const [ change, invErr, noticeErr ] of [
      [ fs.unlinkSync, /missing its top-level license/, /canonical regular file/ ],
      [ (f) => { fs.unlinkSync(f); fs.symlinkSync("CMakeLists.txt", f); }, /license must be a regular canonical file/, /canonical regular file/ ],
      [ (f) => fs.truncateSync(f, (8 << 20) + 1), /license must be bounded/, /source license changed/ ],
    ]) {
      const licRoot = tempDir(t, "mom-openmp-lic-"), licSrc = openmpSourceFixture(licRoot);
      change(path.join(licSrc, "openmp/LICENSE.TXT"));
      assert.throws(() => openmp.sourceInventory(licSrc), invErr);
      assert.throws(() => openmp.verifyOpenmpNoticeInput(licRoot, before.license), noticeErr);
    }
  });

  openmpRootTest("verifyCMakeCache, canonical metadata, archive pins, static outputs, and receipt shapes fail closed", (root) => {
    const cache = path.join(root, "CMakeCache.txt"), expected = { FLAGS: "-DFOO=bar=baz" };
    assert.throws(() => openmp.verifyCMakeCache(cache, {}), { code: "ENOENT" });
    fs.writeFileSync(cache, ""); assert.throws(() => openmp.verifyCMakeCache(cache, {}), /Invalid or excessive OpenMP CMake cache/);
    fs.truncateSync(cache, (8 << 20) + 1); assert.throws(() => openmp.verifyCMakeCache(cache, {}), /Invalid or excessive OpenMP CMake cache/);
    fs.writeFileSync(cache, "# Comment\n// Details: with=equal\nCMAKE_BUILD_TYPE:STRING=Release\nFLAGS:STRING=-DFOO=bar=baz\n");
    assert.deepEqual(openmp.verifyCMakeCache(cache, expected), expected);
    assertThrowsEach((exp) => openmp.verifyCMakeCache(cache, exp), [
      [{ CMAKE_BUILD_TYPE: "Debug" }, /static host recipe: CMAKE_BUILD_TYPE/ ], [{ MISSING_KEY: "1" }, /static host recipe: MISSING_KEY/ ],
    ]);
    fs.writeFileSync(cache, "BUILD_TESTING:BOOL=OFF\nBUILD_TESTING:STRING=ON\n");
    assert.throws(() => openmp.verifyCMakeCache(cache, expected), /Duplicate/);
    const cacheLink = path.join(root, "cache-link"); fs.symlinkSync(cache, cacheLink);
    assertThrowsEach((p) => openmp.verifyCMakeCache(p, expected), [ mkdir(path.join(root, "cache-directory")), cacheLink ], /Invalid or excessive/);

    const plan = openmp.openmpSdkPlan(openmpInputArchive, path.join(root, "sdk"), openmpTools, 2, "linux");
    const writeCache = (vals) => fs.writeFileSync(cache, Object.entries(vals).map(([ k, v ]) => `${k}:STRING=${v}`).join("\n") + "\n");
    writeCache(plan.cache); assert.deepEqual(openmp.verifyCMakeCache(cache, plan.cache), plan.cache);
    for (const [ k, v ] of [
      [ "LIBOMP_ENABLE_SHARED", "ON" ], [ "LIBOMP_USE_QUAD_PRECISION", "OFF" ], [ "OPENMP_ENABLE_LIBOMPTARGET", "ON" ],
      [ "BUILD_TESTING", "ON" ], [ "CMAKE_CXX_COMPILER", "/tmp/clang++" ], [ "CMAKE_CXX_FLAGS", "-O3" ],
      [ "CMAKE_C_FLAGS", "-O3" ], [ "CMAKE_POSITION_INDEPENDENT_CODE", "OFF" ],
    ]) { writeCache({ ...plan.cache, [k]: v }); assert.throws(() => openmp.verifyCMakeCache(cache, plan.cache), new RegExp(k)); }

    const meta = writeFile(path.join(root, "metadata.json"), "{}\n"), metaLink = path.join(root, "metadata-link");
    fs.symlinkSync(meta, metaLink);
    assert.equal(openmp.regularInput(meta, "fixture metadata").size, 3);
    assertThrowsEach((p) => openmp.regularInput(p, "fixture metadata"), [ mkdir(path.join(root, "metadata-directory")), metaLink ], /canonical regular file/);
    const receiptRoot = mkdir(path.join(root, "receipt-root")); fs.symlinkSync(meta, path.join(receiptRoot, "result.json"));
    assert.throws(() => openmp.nativeOpenmpInputs(receiptRoot), /producer receipt must be a canonical regular file/);

    assert.throws(() => openmp.verifyOpenmpArchiveInput(writeFile(path.join(root, "wrong.tar.xz"), "not LLVM")), /exact pinned/);
    const archive = writeFile(path.join(root, "source", openmp.archiveName), "not LLVM");
    const fakeReceipt = { archives: { llvm: { path: archive, sha256: openmp.archiveSha256, bytes: fs.statSync(archive).size }}};
    assert.throws(() => openmp.verifyOpenmpArchiveInput(archive, openmp.archiveSha256, { verify: () => fakeReceipt }), /differs from the immutable/);
    assert.throws(() => openmp.verifyOpenmpArchiveInput(archive, "0".repeat(64), { verify: () => fakeReceipt }), /exact pinned/);

    const libomp = writeArchive(path.join(root, "libomp.a"), "fixture");
    assert.equal(openmp.verifyStaticOutput(libomp, "fixture").sha256, fileHash(libomp));
    fs.writeFileSync(libomp, "not an archive"); assert.throws(() => openmp.verifyStaticOutput(libomp, "fixture"), /static archive/);
    assert.deepEqual(openmp.verifyOpenmpDynamicDependencies(" 0x1 (NEEDED) Shared library: [libc.so.6]\n 0x2 (NEEDED) Shared library: [libm.so.6]\n"), [ "libc.so.6", "libm.so.6" ]);
    assertThrowsEach(openmp.verifyOpenmpDynamicDependencies, [
      ...[ "libiomp5.so", "libimf.so", "libomp.so" ].map((lib) => ` 0x1 (NEEDED) Shared library: [${lib}]\n`),
      " 0x1 (RPATH) Library rpath: [/tmp/compiler]\n",
    ], /Unexpected native|proprietary or shared/);

    const good = { version: 1, role: "linux-static-openmp-sdk", platform: "linux", output: "/tmp/openmp",
      archive: { sha256: openmp.archiveSha256 }, fetchReceipt: { sha256: "a".repeat(64) }, config: { path: "tools.json", sha256: "b".repeat(64) },
      source: {}, plan: {}, tools: {}, toolVersions: {}, recipe: { files: {}, graph: {}}, buildOutput: {}, sdk: {},
      smoke: { run: { status: 0, signal: null }}, logs: {}, sysroot, buildOnly: true, compiled: true, executed: true, publicationQualified: false };
    assert.equal(openmp.assertOpenmpReceiptShape(good), good);
    assert.throws(() => openmp.assertOpenmpReceiptShape({ ...good, sysroot: { baseline: "2.31", receiptSha256: "0".repeat(64) }}), /not built against the pinned glibc 2\.31 sysroot/);
    assertThrowsEach((change) => openmp.assertOpenmpReceiptShape({ ...good, ...change }), [
      { publicationQualified: true }, { archive: { sha256: "0".repeat(64) }}, { config: { ...good.config, path: "other.json" }},
      { smoke: { run: { status: 1, signal: null }}}, { extra: "unexpected" },
    ], /Invalid or stale/);

    const output = path.join(root, "new-sdk"), configFile = writeFile(path.join(root, "tools.json"), "{}\n");
    assert.throws(() => openmp.buildNativeOpenmpSdk("/missing/" + openmp.archiveName, output, { version: 1, jobs: 2, tools: openmpTools }, {}, configFile, fileHash(configFile)), /Linux x64 and MOM_AOT_BUILD_ONLY/);
    assert.equal(fs.existsSync(output), false);
    assert.throws(() => openmp.nativeOpenmpInputs(root), /producer receipt must be a canonical regular file/);
  });
});

const ioTools = { cmake: "/tools/cmake", cc: "/tools/cc", ninja: "/tools/ninja" };
function ioFixture(t) {
  const root = tempDir(t, "mom-native-io-sdk-");
  return sdkReceipt(root, { version: 1, target: "linux", pins: io.ioPins, buildOnly: true, sysroot,
    artifacts: writeArtifacts(root, { "lib/libuv.a": "!<arch>\n", "lib/libz.a": "!<arch>\n", "include/uv.h": "uv", "include/zlib.h": "zlib", "include/zconf.h": "zconf" }) });
}

test.describe("Original static I/O SDK production and admission", () => {
  test("selects pinned libuv/zlib static targets across Linux and Windows and rejects malformed plans/archives", () => {
    assertFields(io.ioPins, { libuv: { ...io.ioPins.libuv, directory: "libuv-v1.51.0" }, zlib: { ...io.ioPins.zlib, directory: "zlib-1.3.1" }});
    assert.ok(Object.isFrozen(io.ioPins) && Object.isFrozen(io.ioPins.libuv));
    const [ uv, z ] = io.nativeIoPlan("/new/sdk", ioTools, 2);
    for (const p of [ uv, z ]) {
      assertIncludes(p.configure, [ "-DCMAKE_C_COMPILER:FILEPATH=" + ioTools.cc, "-DCMAKE_MAKE_PROGRAM:FILEPATH=" + ioTools.ninja ]);
      assert.deepEqual(p.compile.slice(0, 5), [ ioTools.cmake, "--build", p.build, "--parallel", "2" ]);
    }
    assert.ok(uv.compile.at(-1) === "uv_a" && z.compile.at(-1) === "zlibstatic");
    assertIncludes(uv.configure, [ "-DLIBUV_BUILD_SHARED:BOOL=OFF", "-DLIBUV_BUILD_TESTS:BOOL=OFF", "-DLIBUV_BUILD_BENCH:BOOL=OFF" ]);

    const winPlan = io.nativeIoPlan("/new/sdk", ioTools, 2, "win32");
    assert.ok(/libuv\.lib$/.test(winPlan[0].archive) && /zlibstatic\.lib$/.test(winPlan[1].archive));
    assert.equal(winPlan[0].installedArchive, path.join("/new/sdk", "lib", "uv_a.lib"));
    assert.equal(winPlan[1].installedArchive, path.join("/new/sdk", "lib", "zlibstatic.lib"));
    for (const row of winPlan) { assert.ok(row.configure.includes("-DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded")); }

    assertThrowsEach((args) => io.nativeIoPlan(...args), [
      ...[ 0, 17, 1.1, NaN ].map((jobs) => [ "/new/sdk", ioTools, jobs ]),
      [ "/new/sdk", { ...ioTools, ninja: "ninja" }, 2 ], [ "/new/sdk;$bad", ioTools, 2 ], [ "/new/sdk", ioTools, 2, "darwin" ],
    ], /I\/O SDK needs/);
    io.validateIoArchive("libuv-v1.51.0/\nlibuv-v1.51.0/include/uv.h\n", io.ioPins.libuv.directory);
    assertThrowsEach((m) => io.validateIoArchive(m, io.ioPins.libuv.directory),
      [ "", "/libuv-v1.51.0/file", "libuv-v1.51.0/../escape", "other/file", "libuv-v1.51.0/a\\b", "libuv-v1.51.0/a\x00b" ], /archive members/);
    assert.throws(() => io.buildNativeIo({ libuv: "/missing", zlib: "/missing" }, "/new/sdk", ioTools, 2, {}), /MOM_AOT_BUILD_ONLY=1/);
  });

  fixtureTest("complete SDK resolves exact static files, detects raced receipt replacement, and blocks incomplete CLI runs", ioFixture, (f, t) => {
    const receipt = path.join(f.root, "result.json");
    assertFields(io.nativeIoInputs(f.root, "linux"), { include: path.join(f.root, "include"), receipt,
      libraries: [ path.join(f.root, "lib/libuv.a"), path.join(f.root, "lib/libz.a") ], receiptSha256: fileHash(receipt) });
    assert.throws(() => io.nativeIoInputs(f.root, "win32"), /SDK receipt/);

    const archive = path.join(f.root, "lib/libz.a"), open = fs.openSync;
    let reads = 0;
    t.mock.method(fs, "openSync", (file, flags, mode) => { const fd = open(file, flags, mode); if (file === archive && ++reads === 3) { fs.appendFileSync(receipt, "\n"); } return fd; });
    assert.throws(() => io.nativeIoInputs(f.root, "linux"), /receipt changed during admission/);
    assert.equal(reads, 3);
    t.mock.restoreAll();

    if (process.platform === "linux") {
      const cli = ioFixture(t), output = mkdir(path.join(cli.root, "output"));
      delete cli.record.artifacts["include/uv.h"]; cli.save();
      const result = spawnSync(process.execPath, [ path.resolve(__dirname, "../scripts/build-native-application.js"), "/missing/hermes", "/missing/build", output, "--app" ],
        { encoding: "utf8", timeout: 15000, env: { ...process.env, MOM_AOT_IO_SDK: cli.root, MOM_AOT_CPU_CORE: "/missing/core.a", MOM_AOT_GPU_INPUTS: "/missing/gpu.json", MOM_AOT_BUILD_ONLY: "1" }});
      assert.equal(result.status, 1); assert.match(result.stderr, /Incomplete native I\/O SDK/); assert.deepEqual(fs.readdirSync(output), []);
    }
  });

  rejectChanges(ioFixture, (f) => io.nativeIoInputs(f.root, "linux"), [
    [ "missing required header is rejected", /Incomplete/, (f) => { delete f.record.artifacts["include/uv.h"]; f.save(); } ],
    [ "changed staged library bytes are rejected before linking", /bytes changed/, (f) => fs.appendFileSync(path.join(f.root, "lib/libuv.a"), "changed") ],
    [ "unrecorded headers cannot shadow system or original SDK includes", /membership or bytes changed/, (f) => fs.writeFileSync(path.join(f.root, "include/stdio.h"), "unexpected") ],
    [ "extra staged entries cannot turn SDK admission into an unbounded tree scan", /bounded native I\/O SDK tree/, (f) => {
      for (let n = 0; n < 257; n++) { fs.writeFileSync(path.join(f.root, `include/extra${n}.h`), "x"); }
    } ],
    [ "unrecorded directory symlinks are rejected rather than traversed", /bounded native I\/O SDK tree/, (f) => fs.symlinkSync(f.root, path.join(f.root, "include/loop")), nonWindows ],
    [ "receipt hash updates cannot disguise a non-static application library", /static archives/, (f) => {
      const file = writeFile(path.join(f.root, "lib/libuv.a"), "not an archive"); f.record.artifacts["lib/libuv.a"] = fileHash(file); f.save();
    } ],
    [ "escaping receipt members are rejected without reading outside the SDK", /SDK member/, (f) => { f.record.artifacts["include/../outside.h"] = "hash"; f.save(); } ],
    [ "staged symlinks cannot redirect the library admission check", /bytes changed/, (f) => {
      const file = path.join(f.root, "lib/libuv.a"); fs.unlinkSync(file); fs.symlinkSync(path.join(f.root, "lib/libz.a"), file);
    }, nonWindows ],
    [ "receipt configuration cannot masquerade as an unpinned original source cohort", /SDK receipt/,
      (f) => { f.record.pins = { ...io.ioPins, zlib: { ...io.ioPins.zlib, sha256: "bad" }}; f.save(); } ],
  ]);
});

const opensslLinuxTools = { ar: "/tools/ar", cc: "/tools/clang", make: "/tools/make", perl: "/tools/perl", ranlib: "/tools/ranlib", tar: "/tools/tar" };
const opensslWinTools = { ar: "/tools/lib.exe", cc: "/tools/cl.exe", link: "/tools/link.exe", make: "/tools/nmake.exe", perl: "/tools/perl.exe", rc: "/tools/rc.exe", tar: "/tools/tar.exe" };
const logicalArgs = (plan) => plan.configure.filter((arg) => arg.startsWith("--prefix=") || arg.startsWith("--openssldir="));

function opensslSdkFixture(t, platform = "linux") {
  const root = tempDir(t, "mom-native-openssl-"), ext = platform === "win32" ? ".lib" : ".a", executable = platform === "win32" ? "openssl.exe" : "openssl";
  const license = writeFile(path.join(root, "source/LICENSE.txt"), "OpenSSL license notice\n"), binary = Buffer.alloc(256);
  if (platform === "win32") { binary.write("MZ"); binary.writeUInt32LE(128, 0x3c); binary.write("PE\0\0", 128, "binary"); } else { binary.write("\x7fELF", 0, "binary"); }
  const artifacts = writeArtifacts(root, [
    [ "include/openssl/opensslv.h", '#define OPENSSL_VERSION_STR "3.5.9"\n' ], [ "lib/libcrypto" + ext, "!<arch>\n" ],
    [ "lib/libssl" + ext, "!<arch>\n" ], [ "bin/" + executable, binary, 0o755 ],
  ]);
  const tools = Object.fromEntries(openssl.toolNames(platform).map((n) => [ n, { path: "/tools/" + n, sha256: "a".repeat(64) }]));
  const plan = openssl.opensslSdkPlan(root, Object.fromEntries(Object.entries(tools).map(([ k, v ]) => [ k, v.path ])), 1, platform);
  return sdkReceipt(root, {
    version: 1, opensslVersion: openssl.opensslPin.version, platform, target: platform === "win32" ? "VC-WIN64A" : "linux-x86_64",
    archive: { path: "/source/openssl-3.5.9.tar.gz", sha256: openssl.opensslPin.sha256, bytes: 1024, members: 3 },
    source: { files: 1, bytes: fs.statSync(license).size, sha256: "b".repeat(64), notice: { path: "source/LICENSE.txt", sha256: fileHash(license) }},
    sourceDateEpoch: plan.sourceDateEpoch, configure: plan.configure, config: { sha256: "c".repeat(64) },
    tools, recipe: openssl.opensslBuildRecipe(), artifacts, ...(platform === "linux" ? { sysroot } : {}),
    buildOnly: true, executed: false, publicationQualified: false,
  });
}

test.describe("Pinned static OpenSSL SDK production and admission", () => {
  test("pins 3.5.9 static policy, logical DESTDIR/prefix paths, sanitized child env, and VC-WIN64A Windows plans", () => {
    assertFields(openssl.opensslPin, { version: "3.5.9", sha256: "603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a", sourceDateEpoch: 1790640000 });
    assert.deepEqual(openssl.configureOptions, [ "no-shared", "no-module", "no-dso", "no-engine", "no-tests", "no-comp", "no-zlib", "no-zstd", "no-brotli" ]);
    assert.ok(Object.isFrozen(openssl.opensslPin) && Object.isFrozen(openssl.configureOptions));

    for (const jobs of [ 1, 2, 16 ]) {
      const plan = openssl.opensslSdkPlan("/new/openssl", opensslLinuxTools, jobs, "linux");
      assert.equal(plan.configure[2], "linux-x86_64");
      assert.deepEqual(plan.buildCommand, [ opensslLinuxTools.make, "-j", String(jobs), "build_sw" ]);
      assert.deepEqual(plan.installCommand.slice(0, 3), [ opensslLinuxTools.make, "-j", String(jobs) ]);
      assert.equal(plan.parallelJobs, jobs); assertIncludes(plan.configure, openssl.configureOptions);
      assertFields(plan.toolEnvironment, { CC: opensslLinuxTools.cc, AR: opensslLinuxTools.ar, RANLIB: opensslLinuxTools.ranlib, LD: opensslLinuxTools.cc });
      assert.ok(/lib\/libcrypto\.a$/.test(plan.libraries.crypto.replaceAll("\\", "/")) && /bin\/openssl$/.test(plan.executable.replaceAll("\\", "/")));
    }

    const first = openssl.opensslSdkPlan("/new/openssl-a", opensslLinuxTools, 2, "linux"), second = openssl.opensslSdkPlan("/new/openssl-b", opensslLinuxTools, 2, "linux");
    assert.deepEqual(logicalArgs(first), [ "--prefix=/usr/local", "--openssldir=/etc/ssl" ]);
    assert.deepEqual(logicalArgs(second), logicalArgs(first));
    assertFields(first, { sourceDateEpoch: 1790640000, install: path.join("/new/openssl-a", "install"),
      stagedPrefix: path.join("/new/openssl-a/install/usr/local"), installCommand: [ opensslLinuxTools.make, "-j", "2", "DESTDIR=" + first.install, "install_dev" ]});

    const caller = { DESTDIR: "/caller/redirect", source_date_epoch: "1", SOURCE_DATE_EPOCH: "2", MAKEFLAGS: "-e", makefiles: "/caller/injected.mk", MAKEOVERRIDES: "DESTDIR=/caller/redirect" };
    assertFields(openssl.opensslSdkEnvironment(caller, first), { DESTDIR: undefined, source_date_epoch: undefined, SOURCE_DATE_EPOCH: "1790640000", MAKEFLAGS: undefined, makefiles: undefined, MAKEOVERRIDES: undefined });
    assertFields(caller, { DESTDIR: "/caller/redirect", SOURCE_DATE_EPOCH: "2" });

    const winPlan = openssl.opensslSdkPlan("/new/openssl", opensslWinTools, 4, "win32");
    assert.equal(winPlan.configure[2], "VC-WIN64A"); assertIncludes(winPlan.configure, [ "no-shared", "no-asm" ], [ "--MT" ]);
    assertFields(winPlan, { parallelJobs: 1, stagedPrefix: null, sourceDateEpoch: 1790640000, buildCommand: [ opensslWinTools.make, "/NOLOGO", "build_sw" ], installCommand: []});
    assert.deepEqual(logicalArgs(winPlan), [ "--prefix=C:/OpenSSL", "--openssldir=C:/OpenSSL/ssl" ]);
    assert.deepEqual(logicalArgs(openssl.opensslSdkPlan("/other/output", opensslWinTools, 1, "win32")), logicalArgs(winPlan));
    assert.ok(/libssl\.lib$/.test(winPlan.libraries.ssl) && /build\/apps\/openssl\.exe$/.test(winPlan.buildExecutable.replaceAll("\\", "/")));
    assertFields(winPlan.toolEnvironment, { CC: "/tools/cl.exe", LD: "/tools/link.exe", PERL: opensslWinTools.perl });

    const spacedTools = Object.fromEntries(Object.entries(opensslWinTools).map(([ k, f ]) => [ k, f.replace("/tools/", "/SDK Tools/") ]));
    spacedTools["perl"] = "/SDK Tools/Perl/bin/perl.exe";
    const spacedPlan = openssl.opensslSdkPlan("/new/openssl", spacedTools, 2, "win32");
    assert.equal(spacedPlan.configure[0], spacedTools["perl"]);
    assert.deepEqual(spacedPlan.toolEnvironment, { PERL: spacedTools["perl"], CC: spacedTools["cc"], AR: spacedTools["ar"], LD: spacedTools["link"], RC: spacedTools["rc"] });
  });

  test("stages Windows headers safely and rejects invalid plans, traversal archives, bad hashes, and symlinks", (t) => {
    const root = tempDir(t, "mom-native-openssl-"), source = path.join(root, "source"), build = path.join(root, "build"), target = path.join(root, "headers");
    writeFile(path.join(source, "include/openssl/ssl.h"), "original public header");
    writeFile(path.join(source, "include/openssl/ssl.h.in"), "must not be staged");
    writeFile(path.join(build, "include/openssl/configuration.h"), "generated target configuration");
    openssl.stageWindowsHeaders(source, build, target);
    assert.deepEqual(fs.readdirSync(target).sort(), [ "configuration.h", "ssl.h" ]);
    assert.equal(fs.readFileSync(path.join(target, "ssl.h"), "utf8"), "original public header");
    assert.equal(fs.readFileSync(path.join(target, "configuration.h"), "utf8"), "generated target configuration");
    assert.ok(!fs.existsSync(path.join(root, "ossl_static.pdb")));
    assert.throws(() => openssl.stageWindowsHeaders(source, build, target), /EEXIST/);

    const badRoot = tempDir(t, "mom-native-openssl-bad-");
    mkdir(path.join(badRoot, "source/include/openssl/redirect.h")); mkdir(path.join(badRoot, "build/include/openssl"));
    assert.throws(() => openssl.stageWindowsHeaders(path.join(badRoot, "source"), path.join(badRoot, "build"), path.join(badRoot, "headers")), /regular public headers/);

    assertThrowsEach((jobs) => openssl.opensslSdkPlan("/new/sdk", opensslLinuxTools, jobs), [ 0, 17, 1.5, NaN, Infinity ], /jobs/);
    assertThrowsEach((out) => openssl.opensslSdkPlan(out, opensslLinuxTools, 2), [ "relative", "/new/bad;path", "/new/$PATH", "/new/line\nbreak" ], /absolute output/);
    const { tar: _tar, ...missing } = opensslLinuxTools;
    assertThrowsEach((tools) => openssl.opensslSdkPlan("/new/sdk", tools, 2), [{ ...opensslLinuxTools, cc: "clang" }, missing ], /explicit absolute/);
    assert.throws(() => openssl.opensslSdkPlan("/new/sdk", opensslLinuxTools, 2, "darwin"), /Linux\/Windows/);

    const good = "openssl-3.5.9/\nopenssl-3.5.9/Configure\nopenssl-3.5.9/LICENSE.txt\n";
    const modes = "drwxr-xr-x root/root 0 2025-01-01 00:00 openssl-3.5.9/\n-rw-r--r-- root/root 1 2025-01-01 00:00 Configure\n-rw-r--r-- root/root 1 2025-01-01 00:00 LICENSE.txt\n";
    assert.equal(openssl.validateArchive(good, modes), 3);
    assertThrowsEach(([ listing, verbose ]) => openssl.validateArchive(listing, verbose), [
      [ good + "openssl-3.5.9/../../escape\n", modes + "-rw-r--r-- root/root 1 2025-01-01 00:00 escape\n" ],
      [ good + "openssl-3.5.9/link\n", modes + "lrwxrwxrwx root/root 0 2025-01-01 00:00 link -> target\n" ],
      [ good.replace("openssl-3.5.9/LICENSE.txt\n", ""), modes.replace(/-rw-r--r-- root\/root 1 2025-01-01 00:00 LICENSE\.txt\n$/, "") ],
      [ good.replace("openssl-3.5.9/", "other/"), modes ],
    ], /archive|member|Configure|license/i);

    const buildRoot = tempDir(t, "mom-native-openssl-build-"), output = path.join(buildRoot, "new-sdk");
    const config = { version: 1, jobs: 2, tools: writeFiles(buildRoot, openssl.toolNames("linux").map((n) => [ n, "#!/bin/sh\nexit 0\n", 0o755 ])) };
    const archive = writeFile(path.join(buildRoot, "source.tar.gz"), "not the pinned archive");
    assertThrowsEach(([ arc, env ]) => { try { return openssl.buildNativeOpenSsl(arc, output, config, env); } finally { assert.equal(fs.existsSync(output), false); } }, [
      [[ "/missing.tar.gz", {}], /MOM_AOT_BUILD_ONLY=1/ ], [[ "relative.tar.gz", { MOM_AOT_BUILD_ONLY: "1" }], /absolute/ ],
      ...(process.platform === "linux" ? [[[ archive, { MOM_AOT_BUILD_ONLY: "1" }], /SHA256/ ]] : []),
    ]);
    if (process.platform !== "win32") {
      const alias = path.join(buildRoot, "alias.tar.gz"); fs.symlinkSync(archive, alias);
      assert.throws(() => openssl.buildNativeOpenSsl(alias, output, config, { MOM_AOT_BUILD_ONLY: "1" }), /canonical regular file/);
      assert.equal(fs.existsSync(output), false);
      writeFile(path.join(output, "keep"), "unchanged");
      assert.throws(() => openssl.buildNativeOpenSsl(archive, output, config, { MOM_AOT_BUILD_ONLY: "1" }), /new, canonical/);
      assert.equal(fs.readFileSync(path.join(output, "keep"), "utf8"), "unchanged");
    }
  });

  for (const platform of [ "linux", "win32" ]) {
    test(`${platform} SDK admission verifies exact staged headers, archives, CLI and notice`,
      { skip: platform === "linux" && process.platform !== "linux" }, (t) => {
        const f = opensslSdkFixture(t, platform), result = openssl.nativeOpenSslInputs(f.root, platform), license = path.join(f.root, "source/LICENSE.txt");
        assertFields(result, {
          headers: path.join(f.root, "include/openssl"), executable: path.join(f.root, "bin", platform === "win32" ? "openssl.exe" : "openssl"),
          notices: [{ component: "OpenSSL LICENSE", path: license, sha256: fileHash(license) }], receipt: path.join(f.root, "result.json"),
        });
        assert.ok(result.libraries.length === 2 && Object.keys(result.artifacts).length === 4);
        for (const relative of [ ...Object.keys(result.artifacts), "source/LICENSE.txt", "result.json" ]) {
          const file = path.join(f.root, relative); assert.equal(result.files[file], fileHash(file));
        }
      });
  }

  rejectChanges(opensslSdkFixture, (f) => openssl.nativeOpenSslInputs(f.root, "linux"), [
    [ "changed staged header bytes cannot be admitted", /membership or bytes/, (f) => fs.appendFileSync(path.join(f.root, "include/openssl/opensslv.h"), "changed\n"), linuxOnly ],
    [ "unrecorded staged headers cannot be admitted", /membership or bytes/, (f) => fs.writeFileSync(path.join(f.root, "include/openssl/shadow.h"), "shadow\n"), linuxOnly ],
    [ "changed source notices cannot be admitted", /notice changed/, (f) => fs.appendFileSync(path.join(f.root, "source/LICENSE.txt"), "changed\n"), linuxOnly ],
    [ "non-archive library bytes cannot be blessed by receipt mutation", /not an archive/, (f) => {
      const arc = writeFile(path.join(f.root, "lib/libcrypto.a"), "not an archive"); f.record.artifacts["lib/libcrypto.a"] = fileHash(arc); f.save();
    }, linuxOnly ],
    [ "receipt admission pins the source epoch", /Invalid static OpenSSL SDK receipt/, (f) => { f.record.sourceDateEpoch += 1; f.save(); }, linuxOnly ],
    [ "receipt admission pins logical Configure paths", /Configure|receipt/,
      (f) => { f.record.configure = f.record.configure.map((v) => v === "--prefix=/usr/local" ? "--prefix=" + f.root : v); f.save(); }, linuxOnly ],
  ]);
});

const hermesTools = { git: "/tools/git", cmake: "/tools/cmake", cc: "/tools/cc", cxx: "/tools/cxx", ninja: "/tools/ninja" };
const hermesPlan = (jobs = 2, platform = "linux") => hermes.hermesSdkPlan("/source/hermes", "/sdk/new-hermes", hermesTools, jobs, platform);

test.describe("Original Static Hermes SDK source production", () => {
  test("pins revision, native builtin JS without JIT/N-API, static release artifacts, Windows clang-cl recipe, and target bounds", () => {
    assert.equal(hermes.hermesPins.revision, "26fbb82fad39d9d06901adb1d6d630dacc84c877"); assert.ok(Object.isFrozen(hermes.hermesPins));
    const p = hermesPlan(3);
    assert.deepEqual(p.patches, [ "runtime/hermes-host-rejections.patch" ]);
    assertIncludes(p.configure, [
      "-DHERMESVM_INTERNAL_JAVASCRIPT_NATIVE:BOOL=ON", "-DHERMESVM_ALLOW_JIT:STRING=0", "-DHERMES_ENABLE_NAPI:BOOL=OFF",
      "-DBUILD_SHARED_LIBS:BOOL=OFF", "-DHERMES_BUILD_SHARED_JSI:BOOL=OFF", "-DCMAKE_BUILD_TYPE:STRING=Release",
      "-DCMAKE_MAKE_PROGRAM:FILEPATH=" + hermesTools.ninja,
    ]);
    assert.doesNotMatch(JSON.stringify(p.configure), /march=native|Debug|node-gyp/);
    assert.ok(/libhermesvmlean_a\.a$/.test(p.artifacts.runtime) && /libjsi\.a$/.test(p.artifacts.jsi));
    assert.equal(p.artifacts.compiler, path.join("/sdk/new-hermes", "build/bin/shermes"));
    assert.deepEqual(p.compile.slice(0, 5), [ hermesTools.cmake, "--build", p.build, "--parallel", "3" ]);
    assert.deepEqual(p.compile.slice(-5), [ "shermes", "hermesvmlean_a", "hermesPublic", "jsi", "boost_context" ]);

    const win = hermesPlan(2, "win32");
    assert.deepEqual(win.patches, [ "runtime/hermes-host-rejections.patch", "runtime/hermes-clang-cl.patch" ]);
    assert.ok(win.configure.includes("-DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded"));
    assert.ok(/shermes\.exe$/.test(win.artifacts.compiler) && /hermesvmlean_a\.lib$/.test(win.artifacts.runtime) && /boost_context\.lib$/.test(win.artifacts.context));
    assertIncludes(hermes.hermesSdkPlan("/source SDK", "/new SDK", hermesTools, 2).configure, [ path.join("/new SDK", "source") ], [ "sh" ]);
  });

  test("Windows DateUtil uses standard CRT math only for the Intel host compiler", (t) => {
    const patch = fs.readFileSync(path.join(__dirname, "../runtime/hermes-clang-cl.patch"), "utf8");
    const start = patch.indexOf("diff --git a/lib/VM/CMakeLists.txt b/lib/VM/CMakeLists.txt"); assert.ok(start >= 0);
    const policy = patch.slice(start).split("\n").filter((l) => /^\+(?!\+)/.test(l)).map((l) => l.slice(1)).join("\n");
    const root = tempDir(t, "mom-hermes-date-policy-");
    writeFile(path.join(root, "CMakeLists.txt"), [
      "cmake_minimum_required(VERSION 3.20)", "project(HermesHostPolicy NONE)", `set(WIN32 ${"$"}{MOM_TEST_WINDOWS})`, policy,
      "get_source_file_property(date_options JSLib/DateUtil.cpp COMPILE_OPTIONS)",
      "get_source_file_property(other_options JSLib/Math.cpp COMPILE_OPTIONS)",
      'if(MOM_TEST_EXPECT_FLAG)\n  if(NOT date_options STREQUAL "-fno-builtin")\n    message(FATAL_ERROR "Missing or duplicated DateUtil option")\n  endif()',
      'elseif(NOT date_options STREQUAL "NOTFOUND")\n  message(FATAL_ERROR "DateUtil policy escaped its Windows/Intel scope")\nendif()',
      'if(NOT other_options STREQUAL "NOTFOUND")\n  message(FATAL_ERROR "Other Hermes sources must keep their existing optimization")\nendif()\n',
    ].join("\n"));
    for (const [ name, win, compiler, expected ] of [[ "windows-intel", "ON", "IntelLLVM", "ON" ], [ "windows-clang", "ON", "Clang", "OFF" ], [ "linux-intel", "OFF", "IntelLLVM", "OFF" ]]) {
      expectRun("cmake", [ "-G", "Ninja", "-S", root, "-B", path.join(root, name), "-DMOM_TEST_WINDOWS=" + win,
        "-DCMAKE_CXX_COMPILER_ID=" + compiler, "-DMOM_TEST_EXPECT_FLAG=" + expected ], { timeout: 30000 });
    }
  });

  test("rejects malformed tools, CMake injection paths, overlapping roots, bad jobs/hosts, and scrubs ambient env", () => {
    const combined = { cc: hermesTools.cc, git: hermesTools.git, ninja: hermesTools.ninja, "cmake,cxx": hermesTools.cmake };
    assertThrowsEach((sel) => hermes.hermesSdkPlan("/source", "/output", sel, 2), [{ ...hermesTools, git: "git" }, { ...hermesTools, extra: "tool" }, combined ], /explicit absolute/);
    assertThrowsEach((tail) => hermes.hermesSdkPlan("/source" + tail, "/output", hermesTools, 2), [ ";other", "$ENV{PATH}", '"', "\n" ], /explicit absolute/);
    assert.throws(() => hermesPlan(2, "darwin"), /Linux\/Windows/);
    assertThrowsEach(hermesPlan, [ 0, -1, 17, 2.5, NaN, Infinity ], /jobs in 1..16/);
    assertThrowsEach((out) => hermes.hermesSdkPlan("/source/hermes", out, hermesTools, 2), [ "/source/hermes", "/source/hermes/build", "/source" ], /overlap/);

    const original = { CMAKE_TOOLCHAIN_FILE: "/bad", CXXFLAGS: "-march=native", PYTHONPATH: "/bad", LD_PRELOAD: "/bad", GIT_CONFIG_COUNT: "1", INCLUDE: "sdk", LIB: "sdk", PATH: "/tools" };
    assertFields(nativeSdkEnvironment(original), { CMAKE_TOOLCHAIN_FILE: undefined, CXXFLAGS: undefined, PYTHONPATH: undefined, LD_PRELOAD: undefined, GIT_CONFIG_COUNT: undefined, INCLUDE: "sdk", LIB: "sdk" });
    assert.equal(original.CMAKE_TOOLCHAIN_FILE, "/bad");
  });

  testThrows("no SDK or compiler is touched without the explicit build-only boundary", () => hermes.buildNativeHermes("/missing", "/new", hermesTools, 2, {}), /MOM_AOT_BUILD_ONLY=1/);
  testRejections("source inventory rejects escaping and duplicate names before filesystem access", (names) => hermes.hermesSourceFiles("/missing", names), [ "", "../bad\0", "/bad\0", "a\\bad\0", "a\0a\0" ], /source inventory/);

  directoryTest("tracked-source edits change byte inventory and symlinks are rejected", "mom-hermes-sdk-", (root) => {
    writeFile(path.join(root, "source.cpp"), "old"); const before = hermes.hermesSourceFiles(root, "source.cpp\0");
    writeFile(path.join(root, "source.cpp"), "new"); assert.notDeepEqual(hermes.hermesSourceFiles(root, "source.cpp\0"), before);
    if (process.platform !== "win32") {
      fs.unlinkSync(path.join(root, "source.cpp")); fs.symlinkSync("/etc/passwd", path.join(root, "source.cpp"));
      assert.throws(() => hermes.hermesSourceFiles(root, "source.cpp\0"), /regular files/);
    }
  });
});

test.describe("Native Hermes MSVC-front-end exception and RTTI flags", () => {
  const hasCmake = spawnSync("cmake", [ "--version" ], { encoding: "utf8", timeout: 5000 }).status === 0;
  const fixture = hasCmake ? suiteFixture("mom-hermes-flags-", (directory) => {
    for (const mode of [ "before", "after" ]) {
      const root = path.join(directory, mode);
      writeFiles(root, { "cmake/modules/Hermes.cmake": fs.readFileSync(path.join(__dirname, "native/hermes-flags/Hermes.cmake")),
        "API/jsi/jsi/CMakeLists.txt": fs.readFileSync(path.join(__dirname, "native/hermes-flags/jsi.cmake")) });
      if (mode === "after") {
        expectRun("git", [ "apply", "--include=API/jsi/jsi/CMakeLists.txt", "--include=cmake/modules/Hermes.cmake",
          path.join(__dirname, "../runtime/hermes-clang-cl.patch") ], { cwd: root, timeout: 5000 });
      }
    }
  }) : null;

  for (const id of [ "GNU", "Clang", "MSVC", "clang-cl" ]) {
    for (const enabled of [ false, true ]) {
      test(`${id}: ${enabled ? "enabled" : "disabled"} exceptions/RTTI and required JSI unwinding`, (t) => {
        if (!hasCmake) { t.skip("CMake unavailable"); return; }
        const microsoft = id === "MSVC" || id === "clang-cl", quote = (val) => JSON.stringify(val.replaceAll("\\", "/"));
        const flags = [ "before", "after" ].map((mode) => {
          const root = path.join(fixture.directory, mode), output = path.join(root, `${id}-${enabled}.txt`);
          const script = writeFile(output + ".cmake", [
            "cmake_minimum_required(VERSION 3.20)", `set(CMAKE_CXX_COMPILER_ID ${id === "clang-cl" ? "Clang" : id})`,
            `set(GCC_COMPATIBLE ${id !== "MSVC"})`, `set(CLANG_CL ${id === "clang-cl"})`, `set(MSVC ${microsoft})`,
            `set(HERMES_ENABLE_EH ${enabled})`, `set(HERMES_ENABLE_RTTI ${enabled})`,
            `function(target_compile_options)\nfile(APPEND ${quote(output)} "\u0024{ARGV}\\n")\nendfunction()`,
            "function(add_library)\nendfunction()", "function(target_include_directories)\nendfunction()",
            `include(${quote(path.join(root, "cmake/modules/Hermes.cmake"))})`, "hermes_update_cxx_flags(mom)",
            `include(${quote(path.join(root, "API/jsi/jsi/CMakeLists.txt"))})`, "",
          ].join("\n"));
          expectRun("cmake", [ "-P", script ], { timeout: 5000 });
          return fs.readFileSync(output, "utf8");
        });
        assertIncludes(flags[1], microsoft ? [ enabled ? "/EHsc" : "/EHs-c-", enabled ? "/GR" : "/GR-" ]
          : [ enabled ? "-fexceptions" : "-fno-exceptions", enabled ? "-frtti" : "-fno-rtti" ]);
        if (id === "clang-cl") { assert.notEqual(flags[0], flags[1]); assert.match(flags[1], /jsi;PRIVATE;.*\/EHsc/); } else { assert.equal(flags[0], flags[1]); }
      });
    }
  }
});
