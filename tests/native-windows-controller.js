"use strict";

const { test, assert, fs, path, repo, assertImportExcludes, assertIncludes, assertRows, assertThrowsEach,
  fileHashes, mkdir, mockEnv, spawnOk, tempDir, trySymlink, writeArchive, writeFile, writeJson, os, fixtureTest,
  nativePeFixture, testRows, nativePeFixture: fixture, spawnSync, directoryTest, fixtureTests, plainTempDir,
  compileFlags, discover, linkFlags, unavailable } = require("./common/host-test");
const esbuild = require("esbuild");
const { validateWindowsControllerConfig, windowsControllerPlan, explicitInputFiles, assertStableInputHashes,
  buildNativeWindowsController, runTool, validatePeHeaders, verifyCanonicalBundle, windowsToolEnvironment,
  dependencyHashes, windowsLongPathManifest, windowsLongPathResource,
  windowsSystemImports } = require("../scripts/build-native-windows-controller");
const nativeBundle = require("../scripts/native-bundle");
const hostComponentReader = require("../scripts/native-windows-host-component");
const { buildFileInputs, fileHash } = require("../scripts/build-source-inputs");
const { compileNativeObjects } = require("../scripts/native-object-cache");
const { windowsControllerConfig } = require("./common/local-native-windows");
const { auditNativePePayload, verifyNativePeMap, nativePePages,
  sealNativePePages } = require("../scripts/native-pe-audit");
const { isolateCoffCompilerArchives, verifyCoffArchive,
  auditCoffArchiveInputs } = require("../scripts/native-compiler-isolation");

function appConfig(sdkExtra = {}, root = "/sdk fixture/with spaces") {
  const selected = windowsControllerConfig(root), sdk = name => path.join(root, name);
  selected.application = {
    core: sdk("cpu-core.lib"),
    gpuReceipts: [ "oneapi", "dpcpp", "opencl", "cuda", "hip" ].map(n => sdk(n + ".json")),
    defaultCompiler: "oneapi",
    tools: { llvmObjcopy: sdk("llvm-objcopy"), llvmAr: sdk("llvm-ar") },
    sdk: {
      libraries: [ sdk("static-runtime.lib") ], wholeArchives: [ sdk("static-images.lib") ], objects: [ sdk("resources.obj") ],
      includeRoots: [ sdk("include") ], nvmlHeader: sdk("nvml.h"), hipDriverLibrary: sdk("amdhip64.lib"), ...sdkExtra,
    },
  };
  return selected;
}

function materializeControllerInputs(selected) {
  for (const dir of [
    selected.tools.clangResourceInclude, selected.hermes.source, selected.hermes.build, selected.windowsSdk.sourceRoot,
    ...selected.windowsSdk.includeRoots, ...selected.windowsSdk.libraryRoots, selected.libraries.sourceInclude,
    ...(selected.application?.sdk.includeRoots || []),
  ]) { mkdir(dir); }
  writeJson(selected.windowsSdk.overlay, { roots: []});
  for (const file of [ ...explicitInputFiles(selected), ...(selected.application ? [ selected.application.core ] : []) ]) {
    if (!fs.existsSync(file)) { writeArchive(file); }
  }
}

function manifestResource(image) {
  const pe = image.readUInt32LE(0x3c), optional = pe + 24, sections = image.readUInt16LE(pe + 6), sectionTable = optional + image.readUInt16LE(pe + 20);
  assert.equal(image.readUInt32LE(pe), 0x4550);
  assert.equal(image.readUInt16LE(optional), 0x20b);
  const directory = optional + 112 + 2 * 8, resourceRva = image.readUInt32LE(directory), resourceSize = image.readUInt32LE(directory + 4);
  assert.ok(resourceRva && resourceSize && sections > 0 && sections <= 64);
  const rows = Array.from({ length: sections }, (_, i) => {
    const at = sectionTable + i * 40;
    return { rva: image.readUInt32LE(at + 12), raw: image.readUInt32LE(at + 16), offset: image.readUInt32LE(at + 20) };
  });
  const fileOffset = (rva, bytes) => {
    const row = rows.find(s => rva >= s.rva && rva - s.rva <= s.raw - bytes);
    assert.ok(row);
    return row.offset + rva - row.rva;
  };
  const directoryEntry = (rel, id) => {
    assert.ok(rel >= 0 && rel + 16 <= resourceSize);
    const at = fileOffset(resourceRva + rel, 16), count = image.readUInt16LE(at + 12) + image.readUInt16LE(at + 14);
    assert.ok(count > 0 && count <= 128);
    for (let i = 0; i < count; i++) {
      const entry = at + 16 + i * 8, name = image.readUInt32LE(entry), target = image.readUInt32LE(entry + 4);
      if (!(name & 0x80000000) && name === id) { assert.ok(target & 0x80000000); return target & 0x7fffffff; }
    }
    assert.fail(`Missing resource ID ${id}`);
  };
  const languageAt = fileOffset(resourceRva + directoryEntry(directoryEntry(0, 24), 1), 16);
  assert.ok(image.readUInt16LE(languageAt + 12) + image.readUInt16LE(languageAt + 14) > 0);
  const dataTarget = image.readUInt32LE(languageAt + 20);
  assert.equal(dataTarget & 0x80000000, 0);
  const dataAt = fileOffset(resourceRva + dataTarget, 16), dataRva = image.readUInt32LE(dataAt), dataSize = image.readUInt32LE(dataAt + 4);
  assert.ok(dataTarget + 16 <= resourceSize && dataSize > 0 && dataSize <= 65536);
  const content = fileOffset(dataRva, dataSize);
  return image.subarray(content, content + dataSize);
}

function libraryRootFixture(t) {
  const root = tempDir(t, "mom-win-library-roots-");
  const selected = windowsControllerConfig(path.join(root, "sdk fixture/with spaces")), roots = selected.windowsSdk.libraryRoots;
  materializeControllerInputs(selected);
  const comsupp = writeFile(path.join(roots[0], "comsuppw.lib"), "implicit default library\n");
  const uppercase = writeFile(path.join(roots[1], "extra.LIB"), "another candidate\n");
  const readme = writeFile(path.join(roots[0], "readme.txt"), "not a linker archive\n");
  const nestedLib = writeFile(path.join(roots[0], "nested", "not-top-level.lib"), "nested candidate\n");
  return { root, config: selected, roots, comsupp, uppercase, readme, nestedLib };
}

test.describe("Windows SDK library-root input snapshots", () => {
  test("hashes unlisted top-level archives, rejects candidate drift, and refuses non-regular files", t => {
    const f = libraryRootFixture(t), paths = explicitInputFiles(f.config), hashes = buildFileInputs(paths);
    assertIncludes(paths, [ f.comsupp, f.uppercase ], [ f.readme, f.nestedLib ]);
    assert.equal(f.config.windowsSdk.msvcLibraries.includes(f.comsupp), false);
    assert.equal(hashes[f.comsupp], fileHash(f.comsupp));
    const plan = windowsControllerPlan(f.config, path.join(f.root, "planned"), repo);
    assert.deepEqual(plan.link.args.filter(a => a.startsWith("/libpath:")), f.roots.map(d => "/libpath:" + d));

    function assertChangedSnapshot(before) {
      const after = buildFileInputs(explicitInputFiles(f.config));
      assert.throws(() => assertStableInputHashes(before, after), /input set or contents changed/);
      return after;
    }

    const original = fs.readFileSync(f.comsupp);
    for (const change of [ () => fs.appendFileSync(f.comsupp, "mutated\n"), () => fs.unlinkSync(f.comsupp) ]) {
      change();
      assertChangedSnapshot(hashes);
      fs.writeFileSync(f.comsupp, original);
    }
    const added = writeFile(path.join(f.roots[0], "later-default.lib"), "new candidate\n");
    const withAdded = assertChangedSnapshot(hashes);
    fs.unlinkSync(added);
    assertChangedSnapshot(withAdded);

    const dirLib = mkdir(path.join(f.roots[0], "directory.lib"));
    assert.throws(() => explicitInputFiles(f.config), /library candidate is not a regular file/);
    fs.rmdirSync(dirLib);
    const target = writeFile(path.join(f.root, "target.lib"), "target\n");
    if (trySymlink(path.join(f.roots[0], "alias.lib"), target, "file")) {
      assert.throws(() => explicitInputFiles(f.config), /library candidate is not a regular file/);
    }
  });
});

test.describe("Windows COFF reproducibility", () => {
  test("selected Intel compiler and LLD emit identical objects and PE bytes across build times", {
    skip: (!process.env["MOM_TEST_WINDOWS_CC"] || !process.env["MOM_TEST_WINDOWS_LINKER"]) &&
      "Set MOM_TEST_WINDOWS_CC and MOM_TEST_WINDOWS_LINKER to exercise the pinned tools",
  }, async t => {
    const compiler = process.env["MOM_TEST_WINDOWS_CC"] || "", linker = process.env["MOM_TEST_WINDOWS_LINKER"] || "";
    assert.ok(path.isAbsolute(compiler) && path.isAbsolute(linker));
    const root = tempDir(t, "mom coff repro-"), tools = [ compiler, linker ].map(fileHash), outputs = [];
    const plan = windowsControllerPlan(windowsControllerConfig(), path.join(root, "plan"), repo);
    const compileStamp = plan.compile[0]?.args.filter(a => a === "/Brepro") || [];
    const linkStamp = plan.link.args.filter(a => a === "/Brepro" || a.startsWith("/timestamp:"));
    for (const name of [ "first", "different-depth/second" ]) {
      const cwd = mkdir(path.join(root, name));
      writeFile(path.join(cwd, "fixture.c"), "volatile unsigned char payload[65536] = {1}; void entry(void) { payload[0] = payload[1]; }\n");
      const manifest = writeFile(path.join(cwd, "long-path-aware.res"), windowsLongPathResource());
      const options = { cwd, encoding: "utf8", timeout: 30000, maxBuffer: 64 << 10 };
      for (const [ cmd, args ] of [
        [ compiler, [ "--target=x86_64-pc-windows-msvc", "/nologo", "/c", "/O2", "/GS-", "/Zl", ...compileStamp, "/Fofixture.obj", "fixture.c" ]],
        [ linker, [ "/machine:x64", "/subsystem:console", "/entry:entry", "/nodefaultlib", "/nologo", ...linkStamp, "/manifest:no", manifest, "/out:fixture.exe", "fixture.obj" ]],
      ]) { spawnOk(cmd, args, { ...options, env: windowsToolEnvironment() }); }
      const imageFile = path.join(cwd, "fixture.exe");
      assert.ok(fs.statSync(imageFile).size < 131072);
      const image = fs.readFileSync(imageFile), pe = image.readUInt32LE(0x3c), optional = pe + 24;
      assert.equal(image.readUInt16LE(optional), 0x20b);
      const embeddedManifest = manifestResource(image);
      assert.match(embeddedManifest.toString("utf8") + embeddedManifest.toString("utf16le"), /<ws2:longPathAware>true<\/ws2:longPathAware>/);
      assert.equal(fs.existsSync(imageFile + ".manifest"), false);
      const upx = process.env["MOM_TEST_UPX"];
      if (upx) {
        assert.ok(path.isAbsolute(upx));
        assert.equal(fileHash(upx), require("../scripts/native-packing-tool.json").executable.sha256);
        const packed = path.join(cwd, "packed.exe"), restored = path.join(cwd, "restored.exe");
        for (const args of [
          [ "--no-env", "--best", "--lzma", "--crp-lzma-ds=134217728", "--strip-relocs=0", "--compress-exports=0", "--no-progress", "-o", packed, imageFile ],
          [ "--no-env", "-t", packed ], [ "--no-env", "-d", "-o", restored, packed ],
        ]) { spawnOk(upx, args, options); }
        for (const file of [ packed, restored ]) { assert.deepEqual(manifestResource(fs.readFileSync(file)), embeddedManifest); }
      }
      assert.equal(image.readUInt32LE(optional + 112 + 6 * 8), 0);
      assert.equal(image.readUInt32LE(pe + 8), 0);
      outputs.push([ "fixture.obj", "fixture.exe" ].map(f => fileHash(path.join(cwd, f))));
      if (outputs.length === 1) { await new Promise(resolve => setTimeout(resolve, 1200)); }
    }
    assert.deepEqual(outputs[0], outputs[1]);
    assert.deepEqual([ compiler, linker ].map(fileHash), tools);
  });
});

test.describe("Windows maintained controller build recipe", () => {
  test("data-only producer and planner imports defer esbuild until bundle work", () => {
    const controllerPath = path.join(repo, "scripts/build-native-windows-controller.js");
    const planOutput = path.join(os.tmpdir(), "mom-esbuild-free-plan");
    assertImportExcludes("scripts/run-native-ci.js", [ "esbuild" ], `
      const ci = require("./scripts/run-native-ci.js"), controller = require(${JSON.stringify(controllerPath)});
      if (typeof ci.runStage !== "function" || typeof controller.buildNativeWindowsController !== "function") { throw new Error("missing API"); }
      const plan = controller.windowsControllerPlan(${JSON.stringify(windowsControllerConfig())}, ${JSON.stringify(planOutput)}, ${JSON.stringify(repo)});
      if (!plan || !plan.link) { throw new Error("missing link plan"); }
      let threw = false;
      try { controller.verifyCanonicalBundle("/tmp/entry.js", "/tmp/controller.js", Buffer.alloc(0)); }
      catch (err) { threw = err instanceof Error && err.message === "blocked import: esbuild"; }
      if (!threw) { throw new Error("verifyCanonicalBundle did not request esbuild"); }
    `);
  });

  test("plans host controller and full-application flags, long-path manifests, and embedded CUDA image registries", () => {
    const base = windowsControllerConfig(), hostPlan = windowsControllerPlan(base, path.join(os.tmpdir(), "mom-windows-controller"), repo);
    for (const [ index, cmd ] of hostPlan.compile.entries()) {
      const option = index === 0 ? "/Tc" : "/Tp", at = cmd.args.indexOf(option), source = cmd.args[at + 1];
      assert.ok(at >= 0 && source && path.isAbsolute(source) && /\.(?:c|cpp)$/.test(source));
      assert.equal(cmd.args[at - 1], base.windowsSdk.overlay);
    }
    assert.equal(hostPlan.config.windowsSdk.overlay, base.windowsSdk.overlay);
    assert.equal(hostPlan.aot.cwd, hostPlan.output);
    assert.deepEqual(hostPlan.aot.args.slice(-3), [ "-o", "./controller.c", "./controller.js" ]);
    assert.equal(JSON.parse(JSON.stringify(hostPlan.aot)).cwd, hostPlan.output);
    assert.equal(hostPlan.link.command, base.tools.lldLink);
    const hostLink = hostPlan.link.args, first = hostPlan.compile[0].args;
    assert.equal(first[first.indexOf("-I") + 1], base.tools.clangResourceInclude);
    assertIncludes(hostLink, [
      path.join("/sdk fixture/with spaces", "libuv.lib"), "/timestamp:0", "/entry:wmainCRTStartup",
      "/nodefaultlib:LIBCMT.lib", "/nodefaultlib:OLDNAMES.lib", ...base.windowsSdk.msvcLibraries,
    ], [ "/Brepro", "/manifest:embed", "/nodefaultlib" ]);
    assert.equal(hostPlan.generated.manifest, undefined);
    assert.ok(!hostLink.some(a => a.startsWith("/manifestinput:") || /^\/force(?::|$)/i.test(a)));
    assert.ok(!hostPlan.sources.includes("packed-windows"));
    assert.equal(hostPlan.compile.length, 8);
    for (const { args } of hostPlan.compile) { assertIncludes(args, [ "/Brepro", "/MT", "-nostdinc" ], [ "/GS-" ]); }
    assert.doesNotMatch(JSON.stringify(hostPlan), /intrinsics-shim|environ-shim|MOM_NATIVE_RUNTIME|cpuCore|gpuInputs/);
    assert.ok(!hostLink.some(a => /node|v8|napi/i.test(a.replace(/^\/nodefaultlib:/i, ""))));
    assertRows([ repo, "/source root/é-💎/mo-miner" ], (root) =>
      assert.equal(Reflect.get(windowsControllerPlan(base, "/tmp/mom-windows-policy", root), "policyPath"), "C:\\__mom_builtin__\\GPU-CONFIG.md"));

    const full = appConfig(), fullOutput = "/tmp/mom-full-windows", fullPlan = windowsControllerPlan(full, fullOutput, repo);
    assert.equal(path.basename(fullPlan.generated.executable), "mom.exe");
    assert.equal(fullPlan.compile.length, 12);
    assert.deepEqual(fullPlan.sources.slice(-4), [ "gpu-dispatch", "gpu-forwards", "compiler-gate", "packed-windows" ]);
    assert.ok(!fullPlan.sources.includes("cuda-images"));
    for (const [ index, { args }] of fullPlan.compile.entries()) {
      assertIncludes(args, [ "-MV", "/Brepro" ]);
      assert.equal(args.includes("-DMOM_NATIVE_RUNTIME"), index !== 0);
      if (index) { assert.ok(args.includes("/MT")); }
    }
    const sourceArgs = (plan, file) => plan.compile.find(c => c.args.includes(path.join(repo, file))).args;
    assert.ok(sourceArgs(fullPlan, "runtime/nvidia-metadata.cpp").includes("-DMOM_NATIVE_NVML_METADATA"));
    const guards = fullPlan.compile.filter(c => c.args.includes("/GS-"));
    assert.equal(guards.length, 1);
    assert.ok(guards[0].args.includes(path.join(repo, "runtime/packed-windows.cpp")));
    const { core, sdk } = full.application;
    assertIncludes(fullPlan.link.args, [
      core, "/wholearchive:" + sdk.wholeArchives[0], sdk.objects[0], "/entry:momPackedEntry",
      "/nodefaultlib:sycl-devicelib-host.lib", "/NXCOMPAT", "/DYNAMICBASE", "/HIGHENTROPYVA",
      "/timestamp:0", "/manifest:no", fullPlan.generated.manifest,
    ], [ sdk.hipDriverLibrary, "/Brepro" ]);
    assert.ok(!fullPlan.link.args.some(a => /^\/force(?::|$)/i.test(a)));
    assert.equal(fullPlan.generated.manifest, path.join(fullOutput, "long-path-aware.res"));
    const res = windowsLongPathResource();
    assert.equal(res.readUInt32LE(32), Buffer.byteLength(windowsLongPathManifest));
    assert.deepEqual([ res.readUInt16LE(42), res.readUInt16LE(46) ], [ 24, 1 ]);
    assert.equal(res.subarray(64, 64 + res.readUInt32LE(32)).toString("utf8"), windowsLongPathManifest);
    assert.match(windowsLongPathManifest, /<ws2:longPathAware>true<\/ws2:longPathAware>/);
    assert.ok(!windowsLongPathManifest.includes(fullOutput));

    const imgOutput = path.join(os.tmpdir(), "mom-full-windows-images");
    const imgConfig = appConfig({ cudaImages: "/sdk fixture/with spaces/cuda-images.inc" });
    const imgPlan = windowsControllerPlan(imgConfig, imgOutput, repo);
    assert.equal(imgPlan.sources.filter(n => n === "cuda-images").length, 1);
    assert.equal(imgPlan.sources.at(-1), "cuda-images");
    assertIncludes(sourceArgs(imgPlan, "sycl/cuda-images.cpp"), [ "/std:c++20", "-I", imgOutput ]);
    assert.equal(imgPlan.link.args.filter(f => f === imgPlan.objects["cuda-images"]).length, 1);
    assert.equal(imgPlan.generated.cudaImages, path.join(imgOutput, "cuda-images.inc"));

    imgConfig.windowsSdk.msvcLibraries.push("/sdk fixture/with spaces/nvrtc_static.lib");
    assert.throws(() => windowsControllerPlan(imgConfig, "/tmp/mom-full-windows-images-nvrtc", repo), /static NVRTC libraries/);
    delete imgConfig.application.sdk.cudaImages;
    assert.doesNotThrow(() => windowsControllerPlan(imgConfig, "/tmp/mom-full-windows-static-nvrtc", repo));
  });

  test("preserves C setjmp lowering, binds C++ flags to object cache keys, and excludes Intel host archives from link", t => {
    const root = tempDir(t, "mom win-controller-no-builtin-cache-");
    const planned = windowsControllerPlan(windowsControllerConfig(), path.join(root, "planned"), repo);
    const processSource = path.join(repo, "runtime/process.cpp");
    const processCmd = planned.compile.find(c => c.args.includes(processSource));
    assert.doesNotMatch(planned.compile[0].args.join(" "), /-fno-builtin|ffreestanding|\/Oi-/);
    assert.ok(planned.compile[0].args.includes("/Qno-builtin-memset"));
    assert.ok(!processCmd.args.includes("/Qno-builtin-memset") && processCmd.args.includes("-fno-builtin"));

    const source = writeFile(path.join(root, "runtime/process.cpp"), "int process_fixture() { return 0; }\n");
    const emptyPath = mkdir(path.join(root, "empty-path"));
    const compiler = writeFile(path.join(root, "fake-clang-cl.js"), `#!${process.execPath}\n"use strict";
const fs=require("node:fs"),path=require("node:path"),args=process.argv.slice(2);
const obj=args.find(a=>a.startsWith("-Fo"))?.slice(3), dep=args[args.indexOf("-dependency-file")+2], src=process.env.NATIVE_CACHE_SOURCE;
if(!obj||!dep||!src)process.exit(41);
fs.mkdirSync(path.dirname(obj),{recursive:true});fs.mkdirSync(path.dirname(dep),{recursive:true});
fs.writeFileSync(obj,JSON.stringify(args));fs.writeFileSync(dep,obj+': "'+src+'"\\n');\n`, 0o755);
    const environment = {
      ...Object.fromEntries(Object.entries(windowsToolEnvironment()).filter(([ k ]) => k.toLowerCase() !== "path")),
      PATH: emptyPath, NATIVE_CACHE_SOURCE: source, MOM_NATIVE_NINJA: "",
    };
    const runCache = (name, keepNoBuiltin) => {
      const output = mkdir(path.join(root, name)), object = path.join(output, "process.obj"), depfile = path.join(output, "process.d");
      const args = processCmd.args.map(a => a.replaceAll(planned.output, output).replaceAll(processSource, source));
      if (!keepNoBuiltin) { args.splice(args.indexOf("-fno-builtin"), 1); }
      return compileNativeObjects({
        repo: root, output, namespace: "windows/controller/cache-test",
        commands: [{ command: process.execPath, args: [ compiler, ...args ], source, object, depfile, dependencyFormat: "nmake" }],
        environment, keyFiles: [ compiler ], includeRoots: [],
      });
    };
    assert.equal(runCache("with-no-builtin", true).objects[0]?.cacheHit, false);
    assert.equal(runCache("without-no-builtin", false).objects[0]?.cacheHit, false);
    assert.equal(runCache("without-no-builtin-again", false).objects[0]?.cacheHit, true);

    const libFixture = libraryRootFixture(t), selected = libFixture.config;
    const ircmt = writeFile(path.join(libFixture.roots[0], "LIBIRCMT.LIB"), "pinned Intel archive input\n");
    const mmt = writeFile(path.join(libFixture.roots[0], "LiBmMt.LiB"), "pinned Intel archive input\n");
    selected.windowsSdk.msvcLibraries.push(ircmt, mmt);
    const hashes = buildFileInputs(explicitInputFiles(selected)), plan = windowsControllerPlan(selected, path.join(libFixture.root, "planned"), repo);
    for (const ar of [ ircmt, mmt ]) {
      assert.ok(Object.hasOwn(hashes, ar) && !plan.link.args.includes(ar));
      assert.ok(plan.link.args.includes("/nodefaultlib:" + path.basename(ar).toLowerCase()));
    }
    for (const ar of [ ...selected.windowsSdk.msvcLibraries.filter(f => f !== ircmt && f !== mmt), ...selected.windowsSdk.ucrtLibraries ]) {
      assert.ok(plan.link.args.includes(ar));
    }
    assert.ok(plan.link.args.includes("/defaultlib:libucrt.lib") && !plan.link.args.some(a => /^\/force(?::|$)/i.test(a)));
  });

  test("enforces OS import policy, pragma-free sources, clean env, literal argv, NMake deps, bundle verification, and PE headers", t => {
    const policy = windowsSystemImports();
    policy.push("node.dll");
    assert.equal(windowsSystemImports().includes("node.dll"), false);
    const withOle = windowsControllerConfig();
    withOle.windowsSdk.allowedImports.push("OLEAUT32.dll", "CFGMGR32.dll");
    assert.doesNotThrow(() => validateWindowsControllerConfig(withOle));
    withOle.windowsSdk.allowedImports.push("sycl.dll");
    assert.throws(() => validateWindowsControllerConfig(withOle), /ordinary system DLLs/);

    const walk = dir => fs.readdirSync(dir, { withFileTypes: true }).flatMap(e => e.isDirectory()
      ? walk(path.join(dir, e.name)) : /\.(c|cc|cpp|h|hpp|inc)$/.test(e.name) ? [ path.join(dir, e.name) ] : []);
    const offenders = [ "native", "runtime", "sycl", "xmrig" ].flatMap(d => walk(path.join(repo, d)))
      .filter(file => /#\s*pragma\s+comment\s*\(\s*lib\b/.test(fs.readFileSync(file, "utf8")));
    assert.deepEqual(offenders, []);

    const leakedKeys = [ "CL", "_cl_", "LINK", "INCLUDE", "LIBPATH", "CXXFLAGS", "MOM_NATIVE_RUNTIME" ];
    mockEnv(t, Object.fromEntries(leakedKeys.map(k => [ k, "unreviewed SDK override" ])));
    const toolEnv = windowsToolEnvironment(), pathVal = e => Object.entries(e).find(([ n ]) => n.toLowerCase() === "path")?.[1];
    for (const k of leakedKeys) { assert.equal(Object.hasOwn(toolEnv, k), false); }
    assert.equal(pathVal(toolEnv), pathVal(process.env));

    const root = tempDir(t, "mom-win-controller-checks-"), calls = [];
    runTool("/sdk/clang-cl", [ "literal;$(false)", "space value", 'quote"value' ], root, path.join(root, "tool.log"),
      (command, args, options) => { calls.push({ command, args: [ ...args ], options }); return { status: 0, signal: null }; });
    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0].args, [ "literal;$(false)", "space value", 'quote"value' ]);
    assert.equal(Reflect.get(calls[0].options, "shell"), undefined);

    const out = mkdir(path.join(root, "out")), header = writeFile(path.join(root, "sdk header.h"), "header");
    const dep = writeFile(path.join(root, "fixture.d"), `fixture.o: "${header}"\n`), overlay = writeFile(path.join(root, "overlay.json"), '{"roots":[]}');
    assert.equal(dependencyHashes([ dep ], overlay, out, Date.now() + 1000)[fs.realpathSync(header)], fileHash(header));

    const entry = writeFile(path.join(root, "entry.js"), "module.exports = 1;\n"), bundle = path.join(root, "controller.js");
    esbuild.buildSync(nativeBundle.controllerBundleOptions(entry, bundle));
    const expected = fs.readFileSync(bundle);
    writeFile(entry, "module.exports = 2;\n");
    assert.throws(() => verifyCanonicalBundle(entry, bundle, expected),
      /Native bundle mismatch: actual \d+ bytes SHA256 [0-9a-f]{64}; expected \d+ bytes SHA256 [0-9a-f]{64}/);
    assert.ok(fs.readFileSync(bundle).equals(expected));
    nativeBundle(root);
    writeFile(bundle, "saved bundle\n");
    assertThrowsEach(builder => verifyCanonicalBundle(entry, bundle, fs.readFileSync(bundle), builder), [
      () => ({ metafile: { inputs: {}}, outputFiles: []}),
      () => ({ metafile: { inputs: {}}, outputFiles: [
        { path: bundle, contents: Buffer.from("saved bundle\n") }, { path: bundle + ".map", contents: Buffer.from("map\n") },
      ]}),
    ], /exactly one output/);

    const peHeader = "Format: COFF-x86-64\nImageOptionalHeader {\n  Magic: 0x20B\n  DataDirectory {\n    DelayImportDescriptorRVA: 0x0\n    DelayImportDescriptorSize: 0x0\n  }\n}";
    assert.doesNotThrow(() => validatePeHeaders(peHeader));
    assert.throws(() => validatePeHeaders(peHeader.replace("DelayImportDescriptorRVA: 0x0", "DelayImportDescriptorRVA: 0x1000")), /delay-import directory is not supported/);
    assert.throws(() => validatePeHeaders(peHeader.replace(/^[ ]{4}DelayImportDescriptor[^\n]+\n/gm, "")), /omitted the delay-import directory/);
  });

  test("rejects malformed descriptors, output collisions, and mid-plan host component substitutions", t => {
    assertThrowsEach(mutate => { const c = windowsControllerConfig(); mutate(c); return validateWindowsControllerConfig(c); }, [
      [ c => { c.tools.clangCl = "clang-cl"; }, /absolute tool clangCl/ ],
      [ c => { delete c.hermes; }, /Invalid Windows controller SDK descriptor/ ],
      [ c => { delete c.libraries; }, /Invalid Windows controller SDK descriptor/ ],
      [ c => { delete c.windowsSdk.allowedImports; }, /Allowed Windows imports/ ],
      [ c => { c.cpuCore = "/sdk/core"; }, /Core\/GPU/ ],
      [ c => { c.windowsSdk.importLibraries.push(c.windowsSdk.importLibraries[0]); }, /Duplicate/ ],
      [ c => { c.windowsSdk.allowedImports = [ "node.dll" ]; }, /ordinary system DLLs/ ],
      [ c => { c.target = "aarch64-pc-windows-msvc"; }, /x86_64-pc-windows-msvc/ ],
    ]);

    const root = tempDir(t, "mom-win-host-component-freeze-");
    const occupied = path.join(root, "occupied");
    writeFile(path.join(occupied, "keep"), "keep");
    assert.throws(() => buildNativeWindowsController(path.join(root, "missing.json"), occupied), /new absolute/);
    assert.equal(fs.readFileSync(path.join(occupied, "keep"), "utf8"), "keep");

    const hostRoot = path.join(root, "host-component");
    const selected = appConfig({ objects: [], hostComponent: hostRoot }, path.join(root, "sdk"));
    const manifest = writeFile(path.join(hostRoot, "component.json"), "original receipt\n"), hostLib = writeArchive(path.join(hostRoot, "lib/acpp.lib"));
    const hostFiles = fileHashes([ manifest, hostLib ]);
    let active = false, reads = 0;
    t.mock.method(hostComponentReader, "windowsHostComponentInputs", r => {
      assert.equal(r, hostRoot);
      if (active && ++reads === 1) { writeFile(manifest, "replacement receipt\n"); }
      return { link: { libraries: [ hostLib ]}, files: hostFiles, provenance: {},
        runtimeInputs: { amdhip64: selected.application.sdk.hipDriverLibrary, cudartStatic: hostLib }};
    });
    materializeControllerInputs(selected);
    active = true;
    const descriptor = writeJson(path.join(root, "windows-sdk.json"), selected), output = path.join(root, "out");
    assert.throws(() => buildNativeWindowsController(descriptor, output, {}), /Windows application input changed/);
    assert.equal(reads, 2);
    assert.equal(fs.existsSync(output), false);
  });
});

{
  const { run: runTool } = require("./common/host-test");
  /** Small synthetic loader tables and payloads, not a compiled/mining execution claim. */
  function image() {
    const f = nativePeFixture(), b = f.bytes, data = 8192;
    b.writeUInt32LE(0x40000040, f.table + 40 + 36);
    b.writeUInt32LE(4096, f.optional + 16); b.writeBigUInt64LE(0x140000000n, f.optional + 24);
    b.writeUInt32LE(data + 32, f.optional + 112); b.writeUInt32LE(512, f.optional + 116);
    const exp = data + 32; b.writeUInt32LE(data + 176, exp + 12); b.writeUInt32LE(1, exp + 16);
    b.writeUInt32LE(2, exp + 20); b.writeUInt32LE(2, exp + 24);
    b.writeUInt32LE(data + 128, exp + 28); b.writeUInt32LE(data + 144, exp + 32); b.writeUInt32LE(data + 160, exp + 36);
    b.writeUInt32LE(4112, data + 128); b.writeUInt32LE(4128, data + 132);
    b.writeUInt32LE(data + 192, data + 144); b.writeUInt32LE(data + 208, data + 148);
    b.writeUInt16LE(0, data + 160); b.writeUInt16LE(1, data + 162);
    b.write("mom.exe\0", data + 176); b.write("alpha\0", data + 192); b.write("beta\0", data + 208);
    b.writeUInt32LE(data + 768, f.optional + 120); b.writeUInt32LE(40, f.optional + 124);
    b.writeUInt32LE(data + 1280, data + 768); b.writeUInt32LE(data + 1152, data + 780); b.writeUInt32LE(data + 1312, data + 784);
    b.writeUInt32LE(data + 1312, f.optional + 208); b.writeUInt32LE(24, f.optional + 212);
    b.writeUInt16LE(17, data + 1024); b.write("ExitProcess\0", data + 1026);
    b.writeUInt16LE(29, data + 1072); b.write("CloseHandle\0", data + 1074); b.write("KERNEL32.dll\0", data + 1152);
    for (const start of [ data + 1280, data + 1312 ]) { b.writeBigUInt64LE(BigInt(data + 1024), start); b.writeBigUInt64LE(BigInt(data + 1072), start + 8); }
    return f;
  }

  function pair(t) {
    const root = tempDir(t, "mom-pe-audit-");
    const source = path.join(root, "raw.exe"), restored = path.join(root, "restored.exe"), f = image();
    fs.writeFileSync(source, f.bytes); fs.writeFileSync(restored, f.bytes);
    return { ...f, source, restored, check: () => auditNativePePayload(source, restored), change: (fn) => {
      const data = Buffer.from(f.bytes); fn(data); fs.writeFileSync(restored, data);
    } };
  }

  // Each mutation starts with a fresh copy of the same source. Only the audit may throw.
  function rejected(name, pattern, ...changes) {
    fixtureTest(name, pair, (p) => {
      for (const change of changes) {
        p.change(bytes => change(bytes, p));
        assert.throws(p.check, pattern);
      }
    });
  }

  test.describe("Native PE exact loader bindings", () => {
    test("identical initialized payloads and bindings pass", t => { const p = pair(t), result = p.check(); assert.equal(result.payloads.length, 3); assert.equal(result.exportBindings.length, 64); });
    test("equivalent export tables may move inside the exact export directory", t => {
      const p = pair(t); p.change(b => { b.copy(b, 8192 + 256, 8192 + 144, 8192 + 152); b.writeUInt32LE(8192 + 256, 8192 + 64); }); assert.doesNotThrow(p.check);
    });
    rejected("export name order still satisfies Windows binary lookup", /Unsorted/,
      b => { b.writeUInt32LE(8192 + 208, 8192 + 144); b.writeUInt32LE(8192 + 192, 8192 + 148); });
    rejected("changed export function RVAs are rejected", /bindings/, b => b.writeUInt32LE(4144, 8192 + 128));
    rejected("export names and ordinals remain exact", /bindings/, b => b.write("Alpha", 8192 + 192), b => b.writeUInt16LE(1, 8192 + 160));
    test("forwarded exports retain the exact target", t => {
      const p = pair(t), data = Buffer.from(p.bytes); data.writeUInt32LE(8192 + 224, 8192 + 128); data.write("OTHER.alpha\0", 8192 + 224);
      fs.writeFileSync(p.source, data); fs.writeFileSync(p.restored, data); assert.doesNotThrow(p.check);
      data.write("OTHER.bravo\0", 8192 + 224); fs.writeFileSync(p.restored, data); assert.throws(p.check, /bindings/);
    });
    test("DLL case, advisory hints and IAT lookup fallback preserve imports", t => {
      const p = pair(t); p.change(b => {
        b.write("kernel32.DLL", 8192 + 1152); b.writeUInt16LE(0, 8192 + 1024); b.writeUInt16LE(0, 8192 + 1072);
        b.writeUInt32LE(0, 8192 + 768); b.fill(0, 8192 + 1280, 8192 + 1304); b.fill(0, p.optional + 208, p.optional + 216);
      }); assert.doesNotThrow(p.check);
    });
    rejected("imported names stay case-sensitive", /bindings/, b => b.write("exitProcess", 8192 + 1026));
    rejected("same imported symbols cannot bind to different IAT slots", /bindings/, b => b.writeUInt32LE(8192 + 1320, 8192 + 784));
    test("ordinal imports retain their exact value", t => {
      const p = pair(t), data = Buffer.from(p.bytes); data.writeBigUInt64LE((1n << 63n) | 17n, 8192 + 1280); data.copy(data, 8192 + 1312, 8192 + 1280, 8192 + 1288);
      fs.writeFileSync(p.source, data); fs.writeFileSync(p.restored, data); assert.doesNotThrow(p.check);
      data.writeBigUInt64LE((1n << 63n) | 18n, 8192 + 1280); fs.writeFileSync(p.restored, data); assert.throws(p.check, /bindings/);
    });
    rejected("excessive export tables fail before allocation", /count/, b => b.writeUInt32LE(16385, 8192 + 52));
    test("images without exports still audit every payload byte", t => {
      const p = pair(t), data = Buffer.from(p.bytes); data.fill(0, p.optional + 112, p.optional + 120);
      fs.writeFileSync(p.source, data); fs.writeFileSync(p.restored, data); assert.doesNotThrow(p.check);
      data[8192 + 128] = (data[8192 + 128] || 0) ^ 1; fs.writeFileSync(p.restored, data); assert.throws(p.check, /payload/);
    });
  });

  test.describe("Native PE payload and metadata trust boundaries", () => {
    rejected("real code bytes cannot disappear into a metadata exception", /payload/, b => { b[4219] = 1; });
    rejected("ordinary read-only resources remain byte-identical", /payload/, b => { b[8192 + 2304] = 1; });
    rejected("unreferenced bytes inside an export directory are still exact application payload", /payload/, b => { b[8192 + 300] = 1; });
    test("raw alignment bytes outside VirtualSize do not become application payload", t => {
      const p = pair(t), data = Buffer.from(p.bytes); data.writeUInt32LE(4090, p.table + 8); fs.writeFileSync(p.source, data);
      data[8191] = 1; fs.writeFileSync(p.restored, data); assert.doesNotThrow(p.check);
    });
    test("writable metadata is not a loader-data exception", t => {
      const p = pair(t), data = Buffer.from(p.bytes); data.writeUInt32LE(0xc0000040, p.table + 40 + 36);
      fs.writeFileSync(p.source, data); fs.writeFileSync(p.restored, data); assert.throws(p.check, /read-only/);
    });
    rejected("out-of-section metadata references are rejected", /escapes/, b => b.writeUInt32LE(0xfffffff0, 8192 + 64));
    rejected("unterminated export names cannot scan another section", /Unterminated/,
      b => { b.writeUInt32LE(12287, 8192 + 144); b[12287] = 97; });
    rejected("malformed import-directory sizes fail closed", /header|directory/, (b, p) => b.writeUInt32LE(4095, p.optional + 124));
    test("metadata references cannot exempt executable pages", t => {
      const p = pair(t), data = Buffer.from(p.bytes); data.writeBigUInt64LE(4352n, 8192 + 1280); data.writeBigUInt64LE(4352n, 8192 + 1312); data.write("ExitProcess\0", 4354);
      fs.writeFileSync(p.source, data); fs.writeFileSync(p.restored, data); assert.throws(p.check, /read-only/);
    });
    rejected("entrypoint and stack limits are preserved", /header/,
      (b, p) => b.writeUInt32LE(4128, p.optional + 16),
      (b, p) => b.writeBigUInt64LE(8192n, p.optional + 72));
    test("optional IAT removal is narrow, not an arbitrary directory rewrite", t => {
      const p = pair(t); p.change(b => b.fill(0, p.optional + 208, p.optional + 216)); assert.doesNotThrow(p.check);
      p.change(b => b.writeUInt32LE(8192 + 2304, p.optional + 208)); assert.throws(p.check, /IAT directory/);
    });
    rejected("permission/mitigation changes fail before hashing application data", /layout/,
      (b, p) => b.writeUInt32LE(0x40000020, p.table + 36),
      (b, p) => b.writeUInt16LE(0x60, p.optional + 70));
    test("invalid files fail without modifying the original", t => {
      const p = pair(t); fs.truncateSync(p.restored); assert.throws(p.check, /Missing/); assert.ok(fs.readFileSync(p.source).equals(p.bytes));
      assert.throws(() => auditNativePePayload(path.dirname(p.source), p.restored));
    });
  });

  test.describe("Native Windows exact page-map admission", () => {
    test("admits original disjoint RX, RW and RO sections without reading payloads", () => {
      const f = fixture(), result = nativePePages(f.header, f.bytes.length);
      assert.deepEqual(result, { imageSize: 16384, mapOffset: 12288, mitigations: 0x160, sections: [
        { rva: 4096, size: 4096, flags: 0x60000020 }, { rva: 8192, size: 4096, flags: 0xc0000040 }, { rva: 12288, size: 4096, flags: 0x40000040 },
      ]});
    });
    test("truncated, non-PE and non-x64 headers fail closed", () => {
      const f = fixture();
      for (const size of [ 0, 63, 4095 ]) { assert.throws(() => nativePePages(f.header.subarray(0, size), f.bytes.length), /layout/); }
      for (const offset of [ 0, f.pe, f.pe + 4, f.optional ]) { const bad = Buffer.from(f.header); bad.writeUInt16LE(0, offset); assert.throws(() => nativePePages(bad, f.bytes.length), /layout/); }
    });
    test("file headers smaller than a virtual page retain exact raw offsets", () => {
      const f = fixture(); f.header.writeUInt32LE(1024, f.optional + 60);
      for (let i = 0; i < 3; i++) { f.header.writeUInt32LE(1024 + i * 4096, f.table + i * 40 + 20); }
      assert.equal(nativePePages(f.header, f.bytes.length).mapOffset, 9216);
      f.header.writeUInt32LE(0, f.optional + 60); assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/);
    });
    test("hostile PE/table offsets cannot escape the bounded header", () => {
      for (const value of [ 0, 4090, 0x7fffffff, 0xffffffff ]) { const f = fixture(); f.header.writeUInt32LE(value, 0x3c); assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/); }
      for (const count of [ 0, 65, 65535 ]) { const f = fixture(); f.header.writeUInt16LE(count, f.pe + 6); assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/); }
    });
    test("DLL images and foreign section/file alignment are refused", () => {
      const f = fixture(); f.header.writeUInt16LE(0x2000, f.pe + 22); assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/);
      for (const [ offset, value ] of [[ f.optional + 32, 512 ], [ f.optional + 36, 0 ], [ f.optional + 36, 3 ]]) {
        const g = fixture(); g.header.writeUInt32LE(value || 0, offset); assert.throws(() => nativePePages(g.header, g.bytes.length), /layout/);
      }
    });
    testRows("ASLR, high-entropy addresses and NX cannot be disabled to permit packing", [ 0x20, 0x40, 0x100 ],
      (bit) => { const f = fixture(); f.header.writeUInt16LE(0x160 ^ bit, f.optional + 70); assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/); });
    testRows("executable-writeable or unreadable source pages are never admitted", [ 0xe0000020, 0x20000020, 0x80000040 ],
      (flags) => { const f = fixture(); f.header.writeUInt32LE(flags, f.table + 36); assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/); });
    test("non-loaded target-symbol metadata retains no-access permissions", () => {
      const f = fixture(); f.header.writeUInt32LE(0x40, f.table + 36);
      assert.equal(nativePePages(f.header, f.bytes.length).sections[0]?.flags, 0x40);
    });
    function rejectSectionFields(section, fields) {
      for (const [ offset, value ] of fields) {
        const f = fixture();
        f.header.writeUInt32LE(value, f.table + section * 40 + offset);
        assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/, "section " + section + " offset " + offset + " value " + value);
      }
    }
    test("overlapping, unaligned and overflowing image ranges fail", () => {
      rejectSectionFields(1, [[ 12, 1 ], [ 12, 8193 ], [ 8, 0xffffffff ], [ 12, 0xfffff000 ]]);
    });
    test("overlapping and out-of-file raw sections cannot supply the map", () => {
      rejectSectionFields(1, [[ 20, 4096 ], [ 20, 0xfffff000 ], [ 16, 0xfffff000 ], [ 20, 8193 ]]);
    });
    test("the manifest is exactly one read-only original page", () => {
      rejectSectionFields(2, [[ 8, 8192 ], [ 16, 512 ], [ 36, 0xc0000040 ], [ 36, 0x60000040 ], [ 36, 0x40 ]]);
      const f = fixture();
      f.header.write(".other", f.table + 80);
      assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/);
    });
    test("unmapped image tails and unbounded file sizes cannot bypass the guard", () => {
      const f = fixture(); f.header.writeUInt32LE(20480, f.optional + 56); assert.throws(() => nativePePages(f.header, f.bytes.length), /layout/);
      for (const size of [ 0, NaN, Infinity, 0x80000000 ]) { assert.throws(() => nativePePages(fixture().header, size), /layout/); }
    });
  });

  test.describe("Native Windows page-map sealing", () => {
    function temporary(t) {
      const root = tempDir(t, "mom-pe-pages-");
      const file = path.join(root, "mom.exe"), data = fixture().bytes; fs.writeFileSync(file, data); return { root, file, data };
    }
    test("only the fixed map page changes; code, imports and other data are byte-identical", t => {
      const f = temporary(t), result = sealNativePePages(f.file), after = fs.readFileSync(f.file);
      assert.ok(after.subarray(0, 12288).equals(f.data.subarray(0, 12288))); assert.equal(after.length, f.data.length);
      assert.equal(after.readUInt32LE(12300), 3); assert.equal(after.readUInt32LE(12304), 16384);
      assert.deepEqual(Array.from({ length: 3 }, (_, i) => ({ rva: after.readUInt32LE(12320 + i * 12), size: after.readUInt32LE(12324 + i * 12), flags: after.readUInt32LE(12328 + i * 12) })), result.sections);
    });
    fixtureTest("offline PE admission requires the sealed page map", temporary, (f) => {
      assert.throws(() => verifyNativePeMap(f.file), /exact sealed pre-CRT page map/);
      const result = sealNativePePages(f.file);
      assert.deepEqual(verifyNativePeMap(f.file), result);
    });
    testRows("offline PE admission rejects a changed count, section tuple or reserved byte", [ 12, 32, 4095 ], (relativeOffset, t) => {
      const f = temporary(t), result = sealNativePePages(f.file), bytes = fs.readFileSync(f.file), offset = result.mapOffset + relativeOffset;
      bytes[offset] = (bytes[offset] || 0) ^ 1;
      fs.writeFileSync(f.file, bytes);
      assert.throws(() => verifyNativePeMap(f.file), /exact sealed pre-CRT page map/, "changed map offset " + relativeOffset + " must fail");
    });
    test("sealing twice fails without mutating the first sealed image", t => {
      const f = temporary(t); sealNativePePages(f.file); const first = fs.readFileSync(f.file);
      assert.throws(() => sealNativePePages(f.file), /already sealed/); assert.ok(first.equals(fs.readFileSync(f.file)));
    });
    fixtureTest("corrupt slot identity or nonzero reserved bytes are not overwritten", temporary, (f) => {
      for (const offset of [ 12288, 12296, 12308, 16383 ]) {
        const bytes = Buffer.from(f.data); bytes[offset] = (bytes[offset] || 0) ^ 1; fs.writeFileSync(f.file, bytes);
        assert.throws(() => sealNativePePages(f.file), /corrupted/); assert.ok(bytes.equals(fs.readFileSync(f.file)));
      }
    });
    test("a malformed image fails before the map page is written", t => {
      const f = temporary(t), bad = Buffer.from(f.data); bad.writeUInt32LE(0xffffffff, 0x3c); fs.writeFileSync(f.file, bad);
      assert.throws(() => sealNativePePages(f.file), /layout/); assert.ok(bad.equals(fs.readFileSync(f.file)));
    });
    test("empty and directory inputs fail promptly", t => {
      const f = temporary(t); fs.truncateSync(f.file);
      assert.throws(() => sealNativePePages(f.file), /Truncated/); assert.throws(() => sealNativePePages(f.root));
    });
  });

  {
    function makeArchive(rows) {
      const table = Buffer.concat(rows.map(row => Buffer.from(row.name + "/\n"))), chunks = [ Buffer.from("!<arch>\n") ];
      const header = (token, size) => Buffer.from(token.padEnd(16) + "0".padEnd(12) + "0".padEnd(6) + "0".padEnd(6) +
        "100644".padEnd(8) + String(size).padEnd(10) + "`\n", "ascii");
      chunks.push(header("//", table.length), table, table.length % 2 ? Buffer.from("\n") : Buffer.alloc(0));
      let offset = 0;
      for (const row of rows) {
        chunks.push(header("/" + offset, row.data.length), Buffer.from(row.data), row.data.length % 2 ? Buffer.from("\n") : Buffer.alloc(0));
        offset += Buffer.byteLength(row.name + "/\n");
      }
      return Buffer.concat(chunks);
    }

    /** @returns Minimal x64 COFF object with one initialized section. */
    function minimalCoff() {
      const object = Buffer.alloc(64);
      object.writeUInt16LE(0x8664, 0); object.writeUInt16LE(1, 2);
      object.write(".text", 20, 8, "ascii"); object.writeUInt32LE(4, 36); object.writeUInt32LE(60, 40); object.writeUInt32LE(0x60000020, 56);
      object.set([ 0xc3, 0x90, 0x90, 0x90 ], 60);
      return object;
    }

    function auditFixture(t, rows, objects = rows) {
      const root = plainTempDir(t, "mom-coff-input-audit-"), build = mkdir(path.join(root, "build"));
      for (const row of objects) {
        if (row.name.startsWith("../")) { continue; }
        const file = path.join(build, ...row.name.split("/"));
        if (!fs.existsSync(file)) { writeFile(file, row.data); }
      }
      const archive = writeFile(path.join(root, "input.lib"), makeArchive(rows));
      return { root, build, archive };
    }

    test.describe("Exact COFF archive build-input audit", () => {
      test("matches a headerless x64 object set using safe relative member names", t => {
        const name = "src/runtime/CMakeFiles/acpp-rt.dir/runtime.obj", data = minimalCoff(), selected = auditFixture(t, [{ name, data }]);
        const result = auditCoffArchiveInputs(selected.archive, selected.build, [ name ]);
        assert.equal(result.members, 1); assert.deepEqual(result.objects, [{ path: name, bytes: data.length, sha256: fileHash(path.join(selected.build, ...name.split("/"))) }]);
        assert.match(result.archiveSha256, /^[0-9a-f]{64}$/);
      });

      test("rejects ELF input, changed member bytes, extra/missing/duplicate members and traversal", t => {
        const name = "owner/expected.obj", original = minimalCoff();
        const elf = Buffer.alloc(64); elf.set([ 0x7f, 0x45, 0x4c, 0x46 ]);
        const cases = [
          { rows: [{ name, data: elf }], expected: [ name ], error: /COFF payload header/ },
          { rows: [{ name, data: Buffer.from(original).fill(0, 60) }], objects: [{ name, data: original }], expected: [ name ], error: /differs from compiled object/ },
          { rows: [{ name, data: original }, { name: "owner/extra.obj", data: original }], expected: [ name ], error: /Unexpected COFF archive member/ },
          { rows: [{ name, data: original }, { name: "../escape.obj", data: original }], expected: [ name ], error: /Unsafe COFF archive member path/ },
          { rows: [{ name, data: original }, { name, data: original }], expected: [ name ], error: /Duplicate COFF archive member/ },
        ];
        for (const item of cases) {
          const selected = auditFixture(t, item.rows, item.objects);
          assert.throws(() => auditCoffArchiveInputs(selected.archive, selected.build, item.expected), item.error);
        }
        const other = "owner/other.obj", missing = auditFixture(t, [{ name: other, data: original }], [{ name, data: original }, { name: other, data: original }]);
        assert.throws(() => auditCoffArchiveInputs(missing.archive, missing.build, [ name, other ]), /missing expected/);
      });

      test("rejects symlinked expected objects and noncanonical paths without mutation", t => {
        const name = "owner/linked.obj", data = minimalCoff(), selected = auditFixture(t, [{ name, data }]), target = path.join(selected.build, "owner", "target.obj");
        fs.renameSync(path.join(selected.build, "owner", "linked.obj"), target); fs.symlinkSync(target, path.join(selected.build, "owner", "linked.obj"));
        assert.throws(() => auditCoffArchiveInputs(selected.archive, selected.build, [ name ]), /canonical regular file/);
        assert.throws(() => auditCoffArchiveInputs(selected.archive, selected.build, [ "../outside.obj" ]), /Invalid or duplicate expected/);
        assert.equal(fs.readFileSync(selected.archive).subarray(0, 8).toString(), "!<arch>\n");
      });
    });

    const tools = Object.fromEntries([ "clang-cl", "llvm-lib", "llvm-ar", "llvm-nm", "llvm-objcopy", "lld-link" ].map(name => [ name, discover(name) ]));
    const skip = Object.values(tools).some(value => !value) ? unavailable : false;

    function run(name, args, cwd) {
      const command = tools[name]; assert.ok(command);
      return runTool(command, args, cwd, 30000, 4 << 20);
    }

    /** Tiny real C++ archive graph: cross-member references, long member names, C entries and
     * shared CRT/OS-style imports. No Windows SDK, executable runtime, network or GPU is needed. */
    function fixture(t, directive = false) {
      const root = tempDir(t, "mom-coff-archive-");
      const archives = [];
      for (const [ name, value ] of [[ "one", 7 ], [ "two", 11 ]]) {
        const helper = path.join(root, name + "-long-compiler-helper-name.cpp"), factory = path.join(root, name + "-factory.cpp");
        fs.writeFileSync(helper, [
          directive ? '#pragma comment(linker, "/include:?value@llvm@@3HA")' : "",
          `namespace llvm { int value = ${value}; int work() { return value; } }`,
          "struct Plain { static int work(); }; int Plain::work() { return llvm::work(); }",
          'extern "C" int HandleAbort() { return Plain::work(); }',
          'extern "C" int LLVMInitializeFixture() { return 1; }',
          `extern "C" int helper_${name}() { return HandleAbort() + LLVMInitializeFixture(); }`,
        ].join("\n") + "\n");
        fs.writeFileSync(factory, `extern "C" int externalBridge(); extern "C" int helper_${name}();\n` +
          `extern "C" int factory_${name}() { return helper_${name}() + externalBridge(); }\n`);
        for (const file of [ helper, factory ]) { run("clang-cl", [ ...compileFlags, file, "-o", file + ".obj" ], root); }
        const archive = path.join(root, name + ".lib");
        run("llvm-lib", [ "/out:" + archive, path.basename(helper) + ".obj", path.basename(factory) + ".obj" ], root); archives.push(archive);
      }
      const entry = path.join(root, "entry.cpp");
      fs.writeFileSync(entry, 'extern "C" int factory_one(); extern "C" int factory_two(); extern "C" int externalBridge() { return 1; } extern "C" int mainCRTStartup() { return factory_one() + factory_two(); }\n');
      run("clang-cl", [ ...compileFlags, entry, "-o", entry + ".obj" ], root);
      assert.ok(tools["llvm-objcopy"]); assert.ok(tools["llvm-nm"]); assert.ok(tools["llvm-ar"]);
      const options = { archives: archives.slice(0, 1), tools: { llvmObjcopy: tools["llvm-objcopy"], llvmNm: tools["llvm-nm"], llvmAr: tools["llvm-ar"] }, output: path.join(root, "isolated"), prefix: "mom_compiler_", entryPoints: [ "factory_one" ]};
      return { root, archives, entry: entry + ".obj", options };
    }

    const archiveTest = fixtureTests({}, fixture);

    test.describe("Source-preserving Windows compiler archives", { skip }, () => {
      archiveTest("resolves real duplicate compiler definitions without suppressing linker errors", selected => {
        const command = tools["lld-link"]; assert.ok(command);
        const args = [ ...linkFlags, "/out:" + path.join(selected.root, "proof.exe") ];
        const before = spawnSync(command, [ ...args, ...selected.archives, selected.entry ], { encoding: "utf8", timeout: 30000 });
        assert.notEqual(before.status, 0); assert.match(before.stderr, /duplicate symbol/);
        const result = isolateCoffCompilerArchives(selected.options);
        run("lld-link", [ ...args, ...result.transformed.map(row => row.output), selected.archives[1] || "", selected.entry ], selected.root);
        assert.equal(result.transformed[0]?.members, 2);
      });
      directoryTest("preserves the MSVC x64 _setjmp hidden frame argument when builtin lowering is enabled", "mom-coff-setjmp-abi-", (root) => {
        const source = path.join(root, "setjmp-abi.c");
        fs.writeFileSync(source, [
          "extern int _setjmp(void *buffer);",
          "__declspec(noinline) int probe(void *buffer) { return _setjmp(buffer); }",
        ].join("\n") + "\n");
        const emit = (label, extraArgs) => {
          const output = path.join(root, label + ".ll");
          run("clang-cl", [ "--driver-mode=gcc", "--target=x86_64-pc-windows-msvc", "-O2", "-S", "-emit-llvm", ...extraArgs, source, "-o", output ], root);
          const ir = fs.readFileSync(output, "utf8");
          const calls = ir.split(/\r?\n/).filter(line => /\bcall\b/.test(line) && line.includes("@_setjmp("));
          assert.equal(calls.length, 1, "fixture must contain exactly one direct _setjmp call");
          const call = calls[0]; assert.ok(call);
          const start = call.indexOf("@_setjmp(") + "@_setjmp(".length, end = call.indexOf(")", start);
          assert.ok(end > start, "fixture must emit a parseable _setjmp argument list");
          return { ir, args: call.slice(start, end).split(",").map(arg => arg.trim()) };
        };
        const builtin = emit("builtin", []), disabled = emit("no-builtin", [ "-fno-builtin" ]);
        assert.equal(builtin.args.length, 2, "MSVC x64 builtin lowering passes the frame as _setjmp's hidden second argument");
        assert.equal(disabled.args.length, 1, "-fno-builtin is a negative control and removes Clang's MSVC setjmp lowering");
        const frame = builtin.ir.match(/^\s*(%[-\w.$]+)\s*=\s*(?:tail\s+)?call\b[^\n]*@llvm\.frameaddress(?:\.[\w.]+)?\(i32 0\)/m)?.[1];
        assert.ok(frame, "builtin lowering must compute the frame address");
        assert.ok(builtin.args[1]?.includes(frame), "_setjmp's hidden argument must be the computed frame address");
      });
      archiveTest("keeps public C bridge and external imports while isolating non-namespace C++ and LLVM C definitions", selected => {
        const result = isolateCoffCompilerArchives(selected.options), text = fs.readFileSync(result.map, "utf8");
        assert.match(text, /\?work@Plain@@/); assert.match(text, /^LLVMInitializeFixture mom_compiler_LLVMInitializeFixture$/m);
        assert.match(text, /^HandleAbort mom_compiler_HandleAbort$/m); assert.doesNotMatch(text, /factory_one|externalBridge/);
        const row = result.transformed[0]; assert.ok(row);
        const symbols = run("llvm-nm", [ "-P", "-g", row.output ], selected.root);
        assert.match(symbols, /^factory_one T /m); assert.match(symbols, /^externalBridge U /m);
        assert.equal(row.inputSha256, fileHash(row.input)); assert.equal(row.sha256, fileHash(row.output));
        assert.equal(result.executed, false); assert.equal(result.publicationQualified, false);
      });
      archiveTest("an explicit private C helper does not rename unrelated runtime ABI definitions", selected => {
        const result = isolateCoffCompilerArchives({ ...selected.options, privateSymbols: [ "HandleAbort" ]});
        assert.equal(result.symbols, 1); assert.equal(fs.readFileSync(result.map, "utf8"), "HandleAbort mom_compiler_HandleAbort\n");
        const row = result.transformed[0]; assert.ok(row);
        const symbols = run("llvm-nm", [ "-P", "-g", "--defined-only", row.output ], selected.root);
        assert.match(symbols, /^factory_one T /m); assert.match(symbols, /^LLVMInitializeFixture T /m); assert.match(symbols, /^\?work@Plain@@/m);
        const other = path.join(selected.root, "invalid");
        assert.throws(() => isolateCoffCompilerArchives({ ...selected.options, output: other, privateSymbols: [ "factory_one" ]}), /Invalid explicit private/);
        assert.equal(fs.existsSync(other), false);
      });
      archiveTest("repeated transforms are deterministic and retain only compact evidence", selected => {
        const first = isolateCoffCompilerArchives(selected.options);
        const second = isolateCoffCompilerArchives({ ...selected.options, output: path.join(selected.root, "second") });
        assert.equal(first.mapSha256, second.mapSha256); assert.equal(first.transformed[0]?.sha256, second.transformed[0]?.sha256);
        assert.equal(first.transformed[0]?.checkedMemberSha256, second.transformed[0]?.checkedMemberSha256);
        assert.equal(fs.existsSync(path.join(first.transformed[0]?.output || "", "before.obj")), false);
        assert.equal(fs.existsSync(path.join(selected.options.output, "before.obj")), false);
        assert.equal(Object.keys(first.sourceHashes).length, 2);
        assert.ok(fs.statSync(path.join(selected.options.output, "result.json")).size < 16384);
      });
      archiveTest("wrong symbol maps cannot pass the independent member audit", selected => {
        const result = isolateCoffCompilerArchives(selected.options), row = result.transformed[0]; assert.ok(row);
        assert.throws(() => verifyCoffArchive(row.input, row.output, new Map(), selected.root), /preservation failed/);
        assert.equal(fs.existsSync(path.join(selected.root, "before.obj")), false);
      });
      archiveTest("independent audit never deletes pre-existing scratch files", selected => {
        const input = selected.archives[0]; assert.ok(input);
        const marker = path.join(selected.root, "before.obj"); fs.writeFileSync(marker, "preserve");
        assert.throws(() => verifyCoffArchive(input, input, new Map(), selected.root), /EEXIST/);
        assert.equal(fs.readFileSync(marker, "utf8"), "preserve");
      });
      test("rewrites symbol-bearing linker roots without altering other object state", t => {
        const selected = fixture(t, true), result = isolateCoffCompilerArchives(selected.options), row = result.transformed[0]; assert.ok(row);
        assert.equal(row.rewrittenMembers, 1); assert.equal(row.members, 2);
        const raw = path.join(selected.root, "rename-only.lib");
        run("llvm-objcopy", [ "--redefine-syms=" + result.map, row.input, raw ], selected.root);
        const names = new Map(fs.readFileSync(result.map, "utf8").trim().split("\n").map(line => { const [ from, to ] = line.split(" "); assert.ok(from && to); return [ from, to ]; }));
        assert.throws(() => verifyCoffArchive(row.input, raw, names, selected.root), /preservation failed/);
        run("lld-link", [ ...linkFlags, "/out:" + path.join(selected.root, "proof.exe"), row.output, selected.archives[1] || "", selected.entry ], selected.root);
        assert.equal(fs.existsSync(path.join(selected.options.output, "directives")), false);
      });
      test("preserves duplicate member names and order while rebuilding a GNU archive index", t => {
        const selected = fixture(t, true), input = selected.archives[0]; assert.ok(input);
        const names = run("llvm-ar", [ "t", input ], selected.root).trim().split(/\r?\n/), files = [];
        for (const [ index, name ] of names.entries()) {
          const directory = path.join(selected.root, "member-" + index); fs.mkdirSync(directory);
          const file = path.join(directory, "duplicate.obj"); fs.copyFileSync(path.join(selected.root, name), file); files.push(file);
        }
        const duplicate = path.join(selected.root, "duplicate.lib"); run("llvm-ar", [ "--format=gnu", "qc", duplicate, ...files ], selected.root);
        const result = isolateCoffCompilerArchives({ ...selected.options, archives: [ duplicate ]}), row = result.transformed[0]; assert.ok(row);
        assert.equal(row.rewrittenMembers, 1); assert.equal(row.members, 2);
        assert.deepEqual(run("llvm-ar", [ "t", row.output ], selected.root).trim().split(/\r?\n/), [ "duplicate.obj", "duplicate.obj" ]);
        run("lld-link", [ ...linkFlags, "/out:" + path.join(selected.root, "proof.exe"), row.output, selected.archives[1] || "", selected.entry ], selected.root);
      });
      archiveTest("rejects missing bridges and retains failed-build evidence", selected => {
        assert.throws(() => isolateCoffCompilerArchives({ ...selected.options, entryPoints: [ "absent" ]}), /Missing.*C bridge/);
        assert.equal(fs.existsSync(path.join(selected.options.output, "definitions-0.log")), true);
        assert.equal(fs.existsSync(path.join(selected.options.output, "result.json")), false);
      });
      archiveTest("rejects existing outputs without overwriting their contents", selected => {
        fs.mkdirSync(selected.options.output);
        const marker = path.join(selected.options.output, "keep"); fs.writeFileSync(marker, "preserve");
        assert.throws(() => isolateCoffCompilerArchives(selected.options), /Invalid.*options/);
        assert.equal(fs.readFileSync(marker, "utf8"), "preserve");
      });
      archiveTest("rejects duplicate physical archives and case-colliding Windows filenames before mutation", selected => {
        const input = selected.archives[0]; assert.ok(input);
        assert.throws(() => isolateCoffCompilerArchives({ ...selected.options, archives: [ input, input ]}), /distinct paths and names/);
        const other = path.join(selected.root, "ONE.lib"); fs.copyFileSync(input, other);
        assert.throws(() => isolateCoffCompilerArchives({ ...selected.options, archives: [ input, other ]}), /distinct paths and names/);
        assert.equal(fs.existsSync(selected.options.output), false);
      });
      archiveTest("rejects relative paths, control characters and invalid public symbols before mutation", selected => {
        assertThrowsEach(options => isolateCoffCompilerArchives({ ...selected.options, ...options }), [
          { output: "relative" }, { prefix: "bad prefix" }, { entryPoints: [ "bad\nname" ]},
          { entryPoints: [ "factory_one\n" ]}, { prefix: "mom_\n" }, { entryPoints: [ "factory_one", "factory_one" ]},
        ], /Invalid.*options/);
        assert.equal(fs.existsSync(selected.options.output), false);
      });
      archiveTest("rejects thin archives and truncated regular archives before mutation", selected => {
        const thin = path.join(selected.root, "thin.lib"), short = path.join(selected.root, "short.lib");
        fs.writeFileSync(thin, "!<thin>\n"); fs.writeFileSync(short, "!<ar");
        for (const input of [ thin, short ]) { assert.throws(() => isolateCoffCompilerArchives({ ...selected.options, archives: [ input ]}), /regular|bounds/); }
        assert.equal(fs.existsSync(selected.options.output), false);
      });
      archiveTest("independent audit rejects changed member identities", selected => {
        const input = selected.archives[0]; assert.ok(input);
        const other = path.join(selected.root, "changed.lib"), data = fs.readFileSync(input);
        // Long names live in the archive name table; changing a harmless member spelling must
        // fail identity validation even if all underlying object code is unchanged.
        const marker = Buffer.from("long-compiler-helper-name"), index = data.indexOf(marker); assert.ok(index > 0);
        data[index] = "X".charCodeAt(0); fs.writeFileSync(other, data);
        assert.throws(() => verifyCoffArchive(input, other, new Map(), selected.root), /identity changed/);
      });
      archiveTest("independent audit rejects a code-byte change with unchanged symbols and relocations", selected => {
        const input = selected.archives[0]; assert.ok(input);
        const other = path.join(selected.root, "corrupt-code.lib"), data = fs.readFileSync(input), text = data.indexOf(Buffer.from(".text\0"));
        assert.ok(text > 20); const objectStart = text - 20, raw = data.readUInt32LE(text + 20); assert.ok(raw > 0);
        const position = objectStart + raw; assert.ok(position < data.length); data[position] = (data[position] || 0) ^ 1; fs.writeFileSync(other, data);
        assert.throws(() => verifyCoffArchive(input, other, new Map(), selected.root), /preservation failed/);
      });
      archiveTest("independent audit rejects malformed member sizes without leaving scratch objects", selected => {
        const input = selected.archives[0]; assert.ok(input);
        const other = path.join(selected.root, "truncated.lib"), data = fs.readFileSync(input);
        data.write("9999999999", 8 + 48, "ascii"); fs.writeFileSync(other, data);
        assert.throws(() => verifyCoffArchive(input, other, new Map(), selected.root), /boundary/);
        assert.equal(fs.existsSync(path.join(selected.root, "after.obj")), false);
      });
    });

    test.describe("Windows native compiler stack policy", { skip }, () => {
      test("native executables inherit LLVM's stack reserve, not the one-MiB PE default", t => {
        const readobj = discover("llvm-readobj"); if (!readobj) { t.skip("llvm-readobj unavailable for PE header inspection"); return; }
        const root = tempDir(t, "mom-windows-stack-");
        const repo = path.resolve(__dirname, ".."), source = path.join(root, "main.cpp");
        fs.writeFileSync(source, "#ifdef MOM_TEST_NATIVE_STACK\n#include " + JSON.stringify(path.join(repo, "runtime/windows-stack.h")) +
          "\n#endif\nextern \"C\" int mainCRTStartup() {return 0;}\n");
        for (const native of [ false, true ]) {
          const object = path.join(root, native ? "native.obj" : "baseline.obj"), executable = object + ".exe";
          run("clang-cl", [ ...compileFlags, ...(native ? [ "-DMOM_TEST_NATIVE_STACK" ] : []), source, "-o", object ], root);
          run("lld-link", [ "/nologo", "/machine:x64", "/subsystem:console", "/entry:mainCRTStartup", "/nodefaultlib", "/out:" + executable, object ], root);
          const result = spawnSync(readobj, [ "--file-headers", executable ], { encoding: "utf8", timeout: 5000 }); assert.equal(result.status, 0, result.stderr);
          assert.equal(Number(result.stdout.match(/SizeOfStackReserve: (\d+)/)?.[1]), native ? 10000000 : 1048576);
          assert.equal(Number(result.stdout.match(/SizeOfStackCommit: (\d+)/)?.[1]), 4096, "Reserve must not become an eager commit");
        }
        assert.match(fs.readFileSync(path.join(repo, "runtime/main.cpp"), "utf8"), /#include "windows-stack.h"/);
        assert.match(fs.readFileSync(path.join(repo, "tests/reference/native-dpcpp-static.cpp"), "utf8"), /#include "..\/..\/runtime\/windows-stack.h"/);
      });
    });
  }
}
