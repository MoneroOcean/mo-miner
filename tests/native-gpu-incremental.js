"use strict";

const { test, assert, fs, path, repo, assertRows, assertThrowsEach, directoryTest, expectRun, mkdir, tempDir,
  writeFile, writeFiles, os, assertFields, mockEnv, plainTempDir, assertProperties, spawnSync,
  fixtureTests } = require("./common/host-test");
const { readScript } = require("./common/logic-win-scripts");
const { adaptiveCppCompileCommands, nativeIncludeRoots, gpuProfile,
  writeAdaptiveCppUmbrella } = require("../scripts/native-gpu-build");
const { dpcppCompileCommands, oneapiCompilerInputs, buildInputs } = require("../scripts/build-native-gpu");
const { windowsGpuCompileCommands, windowsGpuHostFlags, windowsGpuDeviceFlags, windowsGpuSourceFlags,
  validateWindowsGpuConfig } = require("../scripts/build-native-windows-gpu");
const { compileNativeObjects, environmentValue, objectFailure } = require("../scripts/native-object-cache");
const { controllerGeneratedInputs, linuxCompileEnvironment } = require("../scripts/build-native-application");
const vm = require("node:vm");
const { linuxCoreUnits, cpuCompileCommands, cpuIncludeRoots, selectCpuArchiver,
  verifyCpuArchiver } = require("../scripts/build-native-core");
const { fileHash, gypTable, buildDependencies } = require("../scripts/build-source-inputs");

const sources = (commands) => commands.map((command) => path.relative(repo, command.source).split(path.sep).join("/"));
const hostCFlags = [ "-x", "c", "-O3", "-ffp-contract=off", "-fPIC" ];
const orchestratorKeys = [ "MOM_NATIVE_BUILD_OUTPUT", "MOM_NATIVE_BUILD_STAGE", "MOM_NATIVE_OUTPUT", "MOM_NATIVE_SDK",
  "MOM_NATIVE_UPX", "MOM_NATIVE_UPX_SHA256", "HOSTNAME", "GITHUB_JOB", "MOM_NATIVE_APPLICATION_DEADLINE_EPOCH",
  "MOM_NATIVE_COMPONENT_DEADLINE_EPOCH", "MOM_NATIVE_WINDOWS_CONTROLLER_DEADLINE_EPOCH", "MOM_NATIVE_WINDOWS_CORE_DEADLINE_EPOCH",
  "MOM_NATIVE_WINDOWS_GPU_DEADLINE_EPOCH", "MOM_NATIVE_WINDOWS_HOST_SDK_DEADLINE_EPOCH", "MOM_NATIVE_WINDOWS_LLVM_DEADLINE_EPOCH",
  "MOM_NATIVE_WINDOWS_LLVM_RUN_DEADLINE_EPOCH", "CMAKE_BUILD_PARALLEL_LEVEL" ];
const ninja = (() => {
  const result = spawnSync("ninja", [ "--version" ], { encoding: "utf8" });
  return !result.error && result.status === 0 ? "ninja" : undefined;
})();

function checkOrder(commands, files, extension) {
  assert.equal(commands.length, files.length);
  assert.deepEqual(sources(commands), files);
  if (extension) { assert.deepEqual(commands.map((c) => path.basename(c.object)), files.map((_, i) => i + extension)); }
}

function checkGenerated(commands, output, rows) {
  assert.deepEqual(commands.map((c) => c.generatedInputs), rows.map((row) => row.map((file) => path.join(output, file))));
}

function firstObject(result) {
  const item = result.objects[0];
  if (!item) { throw new Error("Native object helper returned no command result"); }
  return item;
}

/** Shared fake compiler emitting object bytes and Make/NMake depfiles without launching a native compiler. */
function cacheFixture(t, prefix = "mom native object cache-") {
  const root = plainTempDir(t, prefix);
  const put = (name, value, mode) => writeFile(path.join(root, name), value, mode);
  const count = put("compile-count", "0");
  const compiler = put("fake-compiler.js", `#!${process.execPath}\n"use strict";
const fs=require("node:fs"),path=require("node:path"),a=process.argv.slice(2);
const source=a[a.indexOf("-c")+1], oi=a.indexOf("-o"), object=oi>=0?a[oi+1]:a.find(x=>x.startsWith("-Fo"))?.slice(3);
const mi=a.indexOf("-MF"), xi=a.indexOf("-dependency-file"), dep=mi>=0?a[mi+1]:xi>=0?a[xi+2]:undefined;
if(!source||!object||!dep)process.exit(41);
const count=${JSON.stringify(count)}, headers=[];
const envNames=${JSON.stringify([ ...orchestratorKeys, "MOM_FORCE_REBUILD", "NATIVE_CACHE_TEST" ])};
const src=fs.readFileSync(source), probe=src.toString().includes('__has_include("a.inc")');
for(let i=0;i<a.length;++i){const arg=a[i];if(arg.startsWith("-I")){const dir=arg.length>2?arg.slice(2):a[++i];if(dir)for(const name of ["kernel.h","generated.inc",...(probe?["a.inc"]:[])]){const file=path.join(dir,name);if(fs.existsSync(file)&&!headers.includes(file))headers.push(file);}}}
const deps=[source,...headers];
const escape=x=>x.replaceAll("\\\\","\\\\\\\\").replaceAll(" ","\\\\ ").replaceAll("#","\\\\#").replaceAll(":","\\\\:");
const token=x=>a.includes("-MV")?'"'+x+'"':escape(x);
fs.writeFileSync(count,String(Number(fs.readFileSync(count,"utf8"))+1));
fs.mkdirSync(path.dirname(object),{recursive:true});fs.mkdirSync(path.dirname(dep),{recursive:true});
fs.writeFileSync(object,Buffer.concat([src,...headers.map(x=>fs.readFileSync(x)),...(probe?[Buffer.from(headers.some(x=>path.basename(x)==="a.inc")?"HAS_A_INC\\n":"NO_A_INC\\n")]:[]),
Buffer.from(JSON.stringify({args:a,env:Object.fromEntries(envNames.map(name=>[name,process.env[name]??null]))}))]));
fs.writeFileSync(dep,token(object)+": "+deps.map(token).join(" ")+"\\n");
const mutate=process.env["NATIVE_CACHE_MUTATE_KEY"];if(mutate)fs.writeFileSync(mutate,"mutated during compile");
console.log("fake compiled");`, 0o755);
  const source = put("native/kernel.cpp", "int kernel() { return 1; }\n"), header = put("native/kernel.h", "#define KERNEL_VALUE 1\n");
  const include = path.join(root, "native");
  const environment = { ...process.env }; delete environment["MOM_NATIVE_CACHE"]; delete environment["MOM_FORCE_REBUILD"];
  const command = (output, { src = source, name = "kernel", includeRoot = include, flags = []} = {}) => {
    const object = path.join(output, name + ".o"), depfile = path.join(output, name + ".d");
    return { command: compiler, args: [ "-I", includeRoot, ...flags, "-MF", depfile, "-c", src, "-o", object ], source: src, object, depfile };
  };
  const run = (output, jobs = [ command(output) ], extra = {}) => {
    fs.mkdirSync(output, { recursive: true });
    const commands = jobs.map((job) => ({ ...job, command: process.execPath, args: [ job.command, ...job.args ]}));
    return compileNativeObjects({ repo: root, output, namespace: "linux/x64/gpu/test", commands, environment,
      includeRoots: [ include ], ...(ninja ? { ninja } : {}), ...extra,
      keyFiles: [ ...new Set([ compiler, ...(extra.keyFiles || []) ]) ]});
  };
  const checkCount = (total) => assert.equal(fs.readFileSync(count, "utf8"), String(total));
  function candidate(name, cacheHit, { flags, finalize, ...options } = {}) {
    const output = path.join(root, name), entry = command(output, { flags });
    const result = run(output, [ entry ], finalize ? { finalize, liveObjects: [ entry.object ], ...options } : options);
    const item = firstObject(result);
    assert.equal(item.status, 0, item.error || name);
    assert.equal(item.cacheHit, cacheHit, name);
    return { ...result, object: item.object };
  }
  return { repo: root, put, count, compiler, source, header, include, environment, command, run, candidate, checkCount };
}

test.describe("Native GPU compile planning", () => {
  test("AdaptiveCpp umbrella retains relative SDK includes after cache relocation", { skip: process.platform !== "linux" }, (t) => {
    const root = tempDir(t, "native-acpp-umbrella-"), sdk = path.join(root, "sdk with spaces"), include = path.join(sdk, "include");
    const output = mkdir(path.join(root, "generated")), legacy = path.join(root, "copied");
    mkdir(path.join(legacy, "sycl"));
    const umbrella = '#include "../hipSYCL/sycl/sycl.hpp"\nnamespace sycl { using namespace hipsycl::sycl; }\n';
    const upstream = writeFile(path.join(include, "SYCL/sycl.hpp"), umbrella);
    writeFile(path.join(include, "hipSYCL/sycl/sycl.hpp"), "namespace hipsycl::sycl { constexpr int sdk_value = 17; }\n");
    const input = writeFile(path.join(root, "fixture.cpp"), "#include <sycl/sycl.hpp>\nstatic_assert(sycl::sdk_value == 17);\n");
    const compile = (generated, stderr) => expectRun("c++", [ "-std=c++17", "-fsyntax-only", "-I", generated, "-isystem", include, input ],
      { timeout: 30000, maxBuffer: 64 << 10, status: stderr ? 1 : 0, stderr });
    fs.copyFileSync(upstream, path.join(legacy, "sycl/sycl.hpp"));
    compile(legacy, /hipSYCL\/sycl\/sycl\.hpp/);
    fs.symlinkSync("sycl", path.join(legacy, "SYCL"), "dir");
    fs.writeFileSync(path.join(legacy, "sycl/sycl.hpp"), "#include <SYCL/sycl.hpp>\n");
    compile(legacy, /include.*(?:depth|nested)|nested.*include/i);
    fs.writeFileSync(path.join(legacy, "sycl/sycl.hpp"), "#include <hipSYCL/sycl/sycl.hpp>\n");
    compile(legacy, /sycl/);
    writeAdaptiveCppUmbrella(sdk, output);
    fs.symlinkSync("sycl", path.join(output, "SYCL"), "dir");
    compile(output);
    assert.ok(!fs.lstatSync(path.join(output, "sycl/sycl.hpp")).isSymbolicLink() && fs.readFileSync(upstream, "utf8") === umbrella);
    assert.throws(() => writeAdaptiveCppUmbrella(sdk, output), /EEXIST/);
    const quoted = path.join(root, 'sdk"quote'), rejected = mkdir(path.join(root, "rejected"));
    writeFile(path.join(quoted, "include/SYCL/sycl.hpp"), umbrella);
    assert.throws(() => writeAdaptiveCppUmbrella(quoted, rejected), /cannot be represented/);
    assert.deepEqual(fs.readdirSync(rejected), []);
    assert.match(readScript("build-native-windows-gpu.js"), /if \(config\.acpp\) \{\s*writeAdaptiveCppUmbrella\(config\.acpp\.source, output\);\s*\}/);
    const linuxGpu = readScript("native-gpu-build.js");
    assert.match(linuxGpu, /"-isystem", path\.join\(inputs\.source, "include"\)/);
    assert.ok(linuxGpu.includes("writeAdaptiveCppUmbrella(inputs.source, output);") && !/fs\.symlinkSync/.test(linuxGpu));
  });

  test("AdaptiveCpp, DPC++, oneAPI, and Windows cache plans preserve source order, mixed frontends, and generated headers", (t) => {
    const acppOut = path.join(os.tmpdir(), "acpp-candidate");
    const acppFiles = [ "sycl/cn-gpu/cn-gpu.cpp", "sycl/pearlhash/pearlhash.cpp", "sycl/kawpow/kawpow.cpp", "sycl/hoohash/host-math.c", "runtime/driver-library.cpp" ];
    const acppFlags = [ "-std=c++20", "-O3", "-I", acppOut ];
    const acppCmds = adaptiveCppCompileCommands(acppFiles, "/sdk/bin/clang++", repo, acppOut, acppFlags, "cuda");
    checkOrder(acppCmds, acppFiles, ".o");
    assert.deepEqual(acppCmds[0]?.args.slice(0, acppFlags.length + 1), [ ...acppFlags, "-DMOM_SYCL_HAS_CUDA" ]);
    assert.deepEqual(acppCmds[1]?.args.slice(0, acppFlags.length + 2), [ ...acppFlags, "-DMOM_SYCL_HAS_CUDA", "-DMOM_EMBEDDED_NVRTC_HEADERS" ]);
    const withFlag = (flag) => sources(acppCmds.filter((c) => c.args.includes(flag)));
    assert.deepEqual(withFlag("-DMOM_SYCL_HAS_CUDA"), acppFiles.slice(0, 2));
    assert.deepEqual(withFlag("-DMOM_EMBEDDED_NVRTC_HEADERS"), [ "sycl/pearlhash/pearlhash.cpp" ]);
    const sycl = "sycl/sycl.hpp", nvrtc = "nvrtc-api/nvrtc.h";
    checkGenerated(acppCmds, acppOut, [[ sycl, nvrtc ], [ sycl, nvrtc, "nvrtc-headers.inc" ], [ sycl ], [], []]);
    assert.deepEqual(acppCmds[3]?.args.slice(0, 5), hostCFlags);
    for (const i of [ 0, 1, 2 ]) {
      const ns = acppCmds[i]?.args.indexOf("-acpp-sscp-hcf-object-id-namespace=acpp-cuda") ?? -1;
      assert.ok(ns >= 1 && acppCmds[i]?.args[ns - 1] === "-mllvm");
    }
    assertRows([ 3, 4 ], (i) => assert.ok(!acppCmds[i]?.args.some((f) => f.startsWith("-acpp-sscp-hcf-object-id-namespace="))));
    for (const profile of [ "hip", "cuda-hip" ]) {
      const [ first ] = adaptiveCppCompileCommands(acppFiles, "/sdk/bin/clang++", repo, acppOut, acppFlags, profile);
      assert.ok(first?.args.includes("-acpp-sscp-hcf-object-id-namespace=acpp-" + profile));
      assert.equal(first.args.includes("-DMOM_SYCL_HAS_CUDA"), profile === "cuda-hip");
    }
    assert.throws(() => adaptiveCppCompileCommands(acppFiles, "/sdk/bin/clang++", repo, acppOut, acppFlags, "omp"), /explicit cuda, hip or cuda-hip/);

    const dpcppOut = path.join(os.tmpdir(), "dpcpp-candidate");
    const dpcppFiles = [ "sycl/c29/c29.cpp", "sycl/kawpow/kawpow.cpp", "sycl/pearlhash/pearlhash.cpp", "sycl/nexapow/validation.cpp", "sycl/hoohash/host-math.c" ];
    const plan = { sources: dpcppFiles, repo, output: dpcppOut, sdk: "/sdk", compiler: "/sdk/bin/clang++", flags: [ "-fsycl", "-DMOM_EMBEDDED_SYCL" ], wrapper: "" };
    const oneapiCmds = dpcppCompileCommands({ ...plan, profile: "oneapi", oneapiCompiler: "/oneapi/bin/icpx" });
    checkOrder(oneapiCmds, dpcppFiles, ".o");
    assert.deepEqual(oneapiCmds.map((c) => c.command), [ ...Array(4).fill("/oneapi/bin/icpx"), path.join("/sdk", "bin/clang") ]);
    assert.ok(oneapiCmds.every((c) => c.generatedInputs.length === 0));
    assert.deepEqual(oneapiCmds[4]?.args.slice(0, 5), hostCFlags);
    for (const profile of [ "dpcpp", "dpcpp-opencl" ]) {
      const selected = dpcppCompileCommands({ ...plan, profile, ...(profile === "dpcpp" ? { cuda: "/sdk/cuda" } : {}) });
      assert.equal(selected[3]?.command, "/sdk/bin/clang++");
      assert.deepEqual(selected[1]?.generatedInputs, []);
      assert.deepEqual(selected[2]?.generatedInputs, profile === "dpcpp" ? [ path.join(dpcppOut, "nvrtc-headers.inc") ] : []);
    }

    const root = tempDir(t, "native-gpu-oneapi-inputs-"), bin = path.join(root, "toolchain/bin");
    const compiler = writeFile(path.join(bin, "icpx"), "compiler fixture\n", 0o755), cfg = writeFile(path.join(bin, "icpx.cfg"), "driver config\n");
    const names = [ "clang", "clang-offload-bundler", "sycl-post-link", "llvm-spirv", "clang-offload-wrapper", "clang-linker-wrapper", "llvm-link", "llvm-foreach", "llc" ];
    const helpers = writeFiles(path.join(bin, "compiler"), names.map((name) => [ name, "helper fixture\n", 0o755 ]));
    const calls = [], spawn = (cmd, args) => {
      calls.push({ cmd, args });
      const stdout = (helpers[args[0]?.slice("-print-prog-name=".length) || ""] || "") + "\n";
      return { status: 0, signal: null, pid: 1, stdout, stderr: "", output: [ null, stdout, "" ]};
    };
    const admitted = { compiler, version: "Intel oneAPI\nConfiguration file: " + cfg + "\n" };
    assert.deepEqual(oneapiCompilerInputs(admitted, spawn), [ ...names.map((n) => fs.realpathSync(helpers[n] || "")), fs.realpathSync(cfg) ]);
    assert.deepEqual(calls.map((c) => c.args[0]), names.map((n) => "-print-prog-name=" + n));
    assert.ok(calls.every((c) => c.cmd === compiler));
    helpers.llc = writeFile(path.join(root, "outside/llc"), "external helper\n", 0o755);
    assert.throws(() => oneapiCompilerInputs(admitted, spawn), /not a regular compiler-root file/);

    const winOut = path.join(os.tmpdir(), "windows-candidate");
    const winCfg = { version: 1, profile: "acpp-cuda", tools: { clang: "/sdk/bin/clang++", clangC: "/sdk/bin/clang" },
      includeRoots: [ "/sdk/include" ], overlay: "/sdk/vfs.json", cuda: { sdk: "/sdk/cuda", nvrtcInclude: "/sdk/nvrtc", headers: "/sdk/nvrtc-headers.inc" },
      acpp: { source: "/acpp/source", generatedInclude: "/acpp/generated", plugin: "/acpp/plugin" }};
    assert.ok(nativeIncludeRoots(windowsGpuHostFlags(winCfg, winOut), repo, winOut).includes(repo));
    const winFiles = [ "sycl/cn-gpu/cn-gpu.cpp", "sycl/pearlhash/pearlhash.cpp", "sycl/kawpow/kawpow.cpp", "sycl/hoohash/host-math.c", "xmrig/base/crypto/keccak.cpp" ];
    const winCmds = windowsGpuCompileCommands({ sourceFiles: winFiles, deviceCount: 3, repo, output: winOut, config: winCfg,
      gpuFlags: [ "--target=x86_64-pc-windows-msvc", "-O3", "-DNDEBUG", "-DDEVICE" ],
      hostFlags: [ "--target=x86_64-pc-windows-msvc", "-O3", "-DNDEBUG", "-DHOST" ], perSourceFlags: [[ "-DCN" ], [ "-DPEARL" ], []]});
    checkOrder(winCmds, winFiles);
    assert.deepEqual(winCmds[0]?.args.slice(0, 6), [ "--target=x86_64-pc-windows-msvc", "-O3", "-DNDEBUG", "-DDEVICE", "-DCN", "-MD" ]);
    assert.deepEqual(winCmds[3]?.args.slice(0, 4), [ "--target=x86_64-pc-windows-msvc", "-mno-incremental-linker-compatible", "-O3", "-DNDEBUG" ]);
    checkGenerated(winCmds, winOut, [[ sycl ], [ sycl, "nvrtc-headers.inc" ], [ sycl ], [], []]);
    for (const [ i, cmd ] of winCmds.entries()) {
      assert.equal(cmd.dependencyFormat, "nmake");
      assert.deepEqual(cmd.args.slice(-8), [ "-MD", "-MV", "-MF", path.join(winOut, `${i}.d`), "-c", path.join(repo, winFiles[i] || ""), "-o", path.join(winOut, `${i}.obj`) ]);
    }
    const winDpc = windowsGpuCompileCommands({ sourceFiles: winFiles, deviceCount: 3, repo, output: winOut,
      config: { version: 1, profile: "dpcpp", tools: winCfg.tools, includeRoots: winCfg.includeRoots, overlay: winCfg.overlay, cuda: winCfg.cuda },
      gpuFlags: [ "-fsycl", "-DMOM_EMBEDDED_SYCL" ], hostFlags: [ "-DHOST" ], perSourceFlags: [[], [], []]});
    assert.deepEqual(winDpc[1]?.generatedInputs, [ path.join(winOut, "nvrtc-headers.inc") ]);
    assert.ok(winDpc[2]?.generatedInputs.length === 0 && winDpc[4]?.generatedInputs.length === 0);
    assert.deepEqual(winDpc[3]?.args.slice(-12), [ "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-builtin",
      "-MD", "-MV", "-MF", path.join(winOut, "3.d"), "-c", path.join(repo, winFiles[3] || ""), "-o", path.join(winOut, "3.obj") ]);
  });

  directoryTest("include-root membership, batch finalization, and CUDA image mode enforce exact graph boundaries", "native-gpu-includes-", (root) => {
    const checkout = path.join(root, "checkout"), localRepo = path.join(checkout, "repo"), output = path.join(root, "candidate");
    const sdk = path.join(root, "sdk"), external = path.join(root, "external"), implicit = path.join(root, "cuda");
    const quote = path.join(external, "quote"), after = path.join(sdk, "after");
    for (const dir of [ localRepo, output, path.join(sdk, "include"), after, path.join(implicit, "include"), external, quote ]) { mkdir(dir); }
    const roots = nativeIncludeRoots([ "-I", external, "--cuda-path=" + implicit, "-iquote" + quote, "-isystem", path.join(sdk, "include"),
      "-idirafter", after, "-I", output, "-I", localRepo, "-I", ".." ], localRepo, output);
    assert.deepEqual(roots, [ external, path.join(implicit, "include"), quote, path.join(sdk, "include"), after, localRepo, checkout ]);
    assert.ok(!roots.includes(path.join(localRepo, "native")));

    for (const [ file, afterStep ] of [
      [ "scripts/native-gpu-build.js", "isolateGpuObjects(inputs.cxx" ],
      [ "scripts/build-native-gpu.js", "const linked = run(compiler" ],
      [ "scripts/build-native-windows-gpu.js", "if (!acpp && run(config.tools.clang, deviceLink" ],
    ]) {
      const src = fs.readFileSync(path.join(repo, file), "utf8");
      assert.ok(src.indexOf("compileNativeObjects(") >= 0 && src.indexOf("compileNativeObjects(") < src.indexOf(afterStep), file);
      assert.match(src, /finalize: true,[\s\S]*?liveObjects:/, file);
      assert.match(src, /keyFiles:\s*compileKeyFiles/, file);
      assert.match(src, /cudaImageInputs\(images\)\.files/, file);
      assert.match(src, /\.\.\.\(images \? \{\s*cudaImages: images\s*\} : \{\}\)/, file);
      assert.doesNotMatch(src, /cudaImageCompileCommand|imageCommand|cuda-images\.cpp|copyFileSync\(images,\s*path\.join\(output,\s*["']cuda-images\.inc/, file);
    }
    const windows = readScript("build-native-windows-gpu.js");
    assert.ok(windows.indexOf("factoryBatch = compileNativeObjects(") < windows.indexOf("const isolated = isolateCoffObjects("));
    assert.match(windows, /liveObjects: \[\s*\.\.\.compileCommands\.map\(item => item\.object\), factoryObject\s*\]/);
    assert.equal((windows.match(/keyFiles:\s*compileKeyFiles/g) || []).length, 2);
    assert.match(windows, /\.\.\.Object.keys\(imageInputs\)/);
    assert.match(windows, /PATH: \[\s*cudaBin, \.\.\.\(env\["PATH"\]/);
    assert.match(windows, /run\(config\.tools\.clang, deviceLink, "device-link", 900000, deviceLinkEnvironment\)/);
    const linuxDpc = readScript("build-native-gpu.js");
    assert.ok(/nvvm\/libdevice\/libdevice\.10\.bc/.test(linuxDpc) && /oneapiCompilerInputs\(oneapi\)/.test(linuxDpc));

    const imgOut = path.join(os.tmpdir(), "cuda-image-candidate"), files = [ "sycl/cn-gpu/cn-gpu.cpp", "sycl/pearlhash/pearlhash.cpp" ];
    const flags = gpuProfile("cuda", true).definitions;
    assert.ok(flags.includes("-DMOM_EMBEDDED_CUDA_IMAGES") && !flags.includes("-DMOM_STATIC_NVRTC") && gpuProfile("cuda").definitions.includes("-DMOM_STATIC_NVRTC"));
    for (const cmd of adaptiveCppCompileCommands(files, "/sdk/bin/clang++", repo, imgOut, flags, "cuda", true)) {
      assert.ok(cmd.args.includes("-DMOM_SYCL_HAS_CUDA") && cmd.args.includes("-acpp-sscp-hcf-object-id-namespace=acpp-cuda"));
      assert.doesNotMatch(cmd.args.join(" "), /NVRTC/);
      assert.deepEqual(cmd.generatedInputs, [ path.join(imgOut, "sycl/sycl.hpp") ]);
    }
    const dpc = dpcppCompileCommands({ sources: files, repo, output: imgOut, sdk: "/sdk", compiler: "/sdk/bin/clang++",
      flags: [ "-fsycl", "-DMOM_EMBEDDED_CUDA_IMAGES" ], wrapper: "", profile: "dpcpp", cuda: "/cuda", images: "/cuda-images.inc" });
    assert.ok(dpc.every((c) => c.generatedInputs.length === 0));
    assert.deepEqual(dpc.map((c) => path.basename(c.object)), [ "0.o", "1.o" ]);

    const [ sdkDir, cudaDir, outDir, imgFile ] = [ "/sdk", "/cuda", "/new-output", "/images.inc" ].map((p) => path.resolve(p));
    assert.deepEqual(buildInputs({ MOM_AOT_CUDA_IMAGES: imgFile }, [ sdkDir, cudaDir, outDir ]),
      { sdk: sdkDir, cuda: cudaDir, output: outDir, images: imgFile, nvrtc: undefined, headers: undefined });
    assert.throws(() => buildInputs({ MOM_AOT_CUDA_IMAGES: "relative" }, [ sdkDir, cudaDir, outDir ]), /absolute/);
    assertThrowsEach((profile) => buildInputs({ MOM_AOT_DPCPP_PROFILE: profile, MOM_AOT_CUDA_IMAGES: imgFile }, [ sdkDir, outDir ]),
      [ "oneapi", "dpcpp-opencl" ], /only valid/);

    const gyp = fs.readFileSync(path.join(repo, "binding.gyp"), "utf8"), wrapper = readScript("cxx-combined.sh");
    for (const profile of [ "dpcpp", "acpp-cuda" ]) {
      const cfg = { version: 1, profile, tools: { clang: "/sdk/clang", clangC: "/sdk/clang-c", llvmNm: "/sdk/nm", llvmReadobj: "/sdk/readobj", llvmObjcopy: "/sdk/objcopy" },
        overlay: "/sdk/vfs.json", includeRoots: [ "/sdk/include" ], cuda: { sdk: "/cuda", images: "/images.inc" },
        ...(profile === "acpp-cuda" ? { acpp: { source: "/acpp", generatedInclude: "/generated", plugin: "/plugin" }} : {}) };
      validateWindowsGpuConfig(cfg);
      const devFlags = windowsGpuDeviceFlags(cfg, [], gyp, wrapper);
      assert.ok(devFlags.includes("-DMOM_EMBEDDED_CUDA_IMAGES") && devFlags.includes("-DMOM_EMBEDDED_SYCL") === (profile === "dpcpp"));
      assert.doesNotMatch(devFlags.join(" "), /NVRTC/);
      assert.doesNotMatch(windowsGpuSourceFlags(cfg, "sycl/pearlhash/pearlhash.cpp", wrapper).join(" "), /NVRTC/);
      assert.throws(() => validateWindowsGpuConfig({ ...cfg, cuda: { ...cfg.cuda, headers: "/old.inc" }}), /CUDA SDK/);
    }
  });
});

test.describe("Native controller object reuse", () => {
  directoryTest("generated controller inputs include only available headers for each source stem", "mom-controller-headers-", (root) => {
    for (const [ stem, header ] of Object.entries({ services: "app-resources.inc", tls: "tls-roots.inc",
      "gpu-dispatch": "gpu-table.h", "gpu-forwards": "gpu-table.h", "cuda-images": "cuda-images.inc", main: "mom-jit-cache-tag.h" })) {
      const file = path.join(root, header);
      assert.deepEqual(controllerGeneratedInputs(stem, root), []);
      fs.writeFileSync(file, "");
      assert.deepEqual(controllerGeneratedInputs(stem, root), [ file ]);
      fs.unlinkSync(file);
    }
  });

  test("fresh application manifests do not invalidate Linux object hits across fresh outputs", (t) => {
    const f = cacheFixture(t, "mom-native-controller-cache-env-");
    const names = [ "MOM_AOT_GPU_INPUTS", "MOM_AOT_CPU_CORE", "MOM_AOT_IO_SDK", "MOM_AOT_NVML_HEADER", "MOM_AOT_OPENSSL_ROOT", "MOM_AOT_BUILD_ONLY" ];
    mockEnv(t, Object.fromEntries(names.map((name) => [ name, process.env[name] ])));
    const build = (pass, cacheHit) => {
      const output = mkdir(path.join(f.repo, "candidate-" + pass)), entry = f.command(output, { name: "main" });
      process.env["MOM_AOT_GPU_INPUTS"] = path.join(f.repo, `gpu-${pass}.json`);
      process.env["MOM_AOT_CPU_CORE"] = path.join(f.repo, `core-${pass}.a`);
      const environment = linuxCompileEnvironment();
      for (const name of names) { assert.equal(Object.hasOwn(environment, name), false, name); }
      const result = f.run(output, [ entry ], { namespace: "linux/controller/app-test", environment, jobs: 1, finalize: true, liveObjects: [ entry.object ]});
      assertFields(result.objects[0], { status: 0, cacheHit });
      return entry.object;
    };
    const first = build("first", false), second = build("second", true);
    assert.deepEqual(fs.readFileSync(second), fs.readFileSync(first));
    f.checkCount(1);
  });
});

const runtimeUnits = [ "native/core.cpp", "native/job.cpp", "xmrig/crypto/common/VirtualMemory.cpp", "xmrig/hw/msr/Msr_linux.cpp" ];
const runtimeFlags = [ "-DMOM_NATIVE_RUNTIME", "-fno-lto", "-ffunction-sections", "-fdata-sections" ];

function editedRepo(t, edit) {
  const root = plainTempDir(t, "mom core table-");
  const table = gypTable(fs.readFileSync(path.join(repo, "binding.gyp"), "utf8")); edit(table);
  writeFile(path.join(root, "binding.gyp"), JSON.stringify(table));
  mkdir(path.join(root, "scripts"));
  for (const name of [ "cpu-cflags.sh", "cpu-feature.sh", "cpu-optflags.sh" ]) {
    fs.copyFileSync(path.join(repo, "scripts", name), path.join(root, "scripts", name));
  }
  return root;
}

function runFrontdoor(t) {
  const root = plainTempDir(t, "mom core frontdoor-"), output = path.join(root, "output"), uv = mkdir(path.join(root, "uv")),
    toolRoot = mkdir(path.join(root, "toolchain/bin")), cc = path.join(toolRoot, "icx"), cxx = path.join(toolRoot, "icpx"),
    archiver = path.join(toolRoot, "llvm-ar"), events = [], compileCommands = [], messages = [];
  writeFile(path.join(uv, "uv.h"), "uv\n");
  for (const tool of [ cc, cxx, archiver ]) { writeFile(tool, "#!/bin/sh\n", 0o755); }
  for (const name of [ "libirc.a", "libsvml.a" ]) { writeFile(path.join(root, name), "runtime\n"); }
  const fakeSpawn = (command, args) => {
    events.push({ command, args: [ ...args ]});
    if (command === "bash") { return { status: 0, signal: null, stdout: path.basename(args[0] || "") === "cpu-optflags.sh" ? "-flto -O3\n" : "-march=x86-64\n", stderr: "" }; }
    if (command === cxx && args[0] === "-print-prog-name=llvm-ar") { return { status: 0, signal: null, stdout: archiver + "\n", stderr: "" }; }
    if (command === cxx && args[0]?.startsWith("-print-file-name=")) {
      return { status: 0, signal: null, stdout: path.join(root, args[0].slice("-print-file-name=".length)) + "\n", stderr: "" };
    }
    const outIdx = args.indexOf("-o");
    if (command === cxx && outIdx >= 0) { fs.writeFileSync(args[outIdx + 1] || "", "lowered\n"); } else if (command === archiver) { fs.writeFileSync(args[1] || "", "archive\n"); } else {
      return { error: Object.assign(new Error("spawn " + command + " ENOENT"), { code: "ENOENT" }), status: null, signal: null, stdout: "", stderr: "" };
    }
    return { status: 0, signal: null, stdout: "", stderr: "" };
  };
  const objectCache = { ...require("../scripts/native-object-cache"),
    compileNativeObjects(options) {
      compileCommands.push(...options.commands.map((c) => ({ command: c.command, args: [ ...c.args ]})));
      const objects = options.commands.map((c) => {
        fs.writeFileSync(c.object, "compiled\n");
        return { object: c.object, status: 0, signal: null, stdout: "", stderr: "", cacheHit: false };
      });
      return { objects, cacheHits: 0, cacheMisses: objects.length, cacheRoot: path.join(root, "object-cache"), ninja: null };
    } };
  const module = { exports: {}}, modules = new Map([
    [ "node:fs", fs ], [ "node:path", path ], [ "node:child_process", { spawnSync: fakeSpawn }],
    [ "./build-source-inputs", { ...require("../scripts/build-source-inputs"), nativeSourceInputs: () => ({}), verifySourceInputs: () => undefined }],
    [ "./native-object-cache", objectCache ],
  ]);
  const localRequire = (name) => modules.get(name) || (() => { throw new Error("Unexpected frontdoor fixture module: " + name); })();
  localRequire.main = module;
  const fakeProcess = { platform: "linux", argv: [ process.execPath, "build-native-core.js", uv, output ], env: { CC: cc, CXX: cxx }, exitCode: undefined };
  vm.runInNewContext(fs.readFileSync(path.join(repo, "scripts/build-native-core.js"), "utf8"), {
    require: localRequire, module, process: fakeProcess, __dirname: path.join(repo, "scripts"),
    console: { log: () => undefined, error(err) { messages.push(String(err)); } }, Buffer,
  }, { filename: path.join(repo, "scripts/build-native-core.js"), timeout: 5000 });
  return { cc, cxx, archiver, root, output, events, compileCommands, exitCode: fakeProcess.exitCode, messages };
}

test.describe("Linux release Core from binding.gyp", { skip: process.platform !== "linux" }, () => {
  test("units follow binding.gyp in archive order with exact flags and reject broken target graphs", (t) => {
    const table = gypTable(fs.readFileSync(path.join(repo, "binding.gyp"), "utf8")), units = linuxCoreUnits(repo, "/sdk/uv/include");
    const tableSources = [ ...table.variables.mom_core_sources, ...table.variables.mom_core_linux_sources ];
    assert.deepEqual(units.map((u) => u.source), [ ...tableSources.filter((f) => !runtimeUnits.includes(f)), ...runtimeUnits, ...units.slice(-2).map((u) => u.source) ]);
    assert.deepEqual(units.slice(-2).map((u) => path.basename(u.source)), [ "blake2b_sse41.c", "blake2b_avx2.c" ]);
    for (const unit of units) {
      const runtime = runtimeUnits.includes(unit.source), perIsa = units.indexOf(unit) >= tableSources.length;
      assert.equal(unit.c, /\.[cS]$/.test(unit.source), unit.source);
      assert.equal(unit.ir, !runtime && !perIsa && !unit.source.endsWith(".S"), unit.source);
      assert.ok(!unit.flags.some((f) => /NODE_GYP|USING_(UV|V8)|BUILDING_NODE|OPENSSL_|include\/node/.test(f)), unit.source);
      if (perIsa) {
        assert.ok(unit.flags.filter((f) => f === "-O3").length === 2 && unit.flags.includes("-fno-lto") &&
          !unit.flags.includes("-DNDEBUG") && !unit.flags.includes("-I/sdk/uv/include"), unit.source);
        continue;
      }
      assert.ok(!unit.flags.includes("-O3") && unit.flags.includes("-flto") && unit.flags.includes("-march=x86-64") &&
        unit.flags.includes("-DNDEBUG") && unit.flags.includes("-DXMRIG_FEATURE_ASM") && unit.flags.includes("-I/sdk/uv/include"), unit.source);
      const tail = runtime ? runtimeFlags : unit.c ? [ "-fmerge-all-constants", "-m64", "-fno-omit-frame-pointer" ] :
        [ "-fno-rtti", "-fno-strict-aliasing", "-std=gnu++20", "-std=c++20" ];
      assert.deepEqual(unit.flags.slice(-tail.length), tail, unit.source);
    }
    assert.deepEqual(units.find((u) => u.source.endsWith("blake2b_sse41.c"))?.flags.filter((f) => f.startsWith("-D")),
      [ "-D_GLIBCXX_USE_CXX11_ABI=1", "-D_FILE_OFFSET_BITS=64", "-D_LARGEFILE_SOURCE", "-D__STDC_FORMAT_MACROS" ]);

    for (const [ label, edit, error ] of [
      [ "shell expansion", (tb) => tb.targets.find((x) => x.target_name === "mom").conditions[0][2]["cflags+"].push("<!(echo -O0)"), /Unrecognized Core entry/ ],
      [ "script outside scripts/", (tb) => tb.targets.find((x) => x.target_name === "mom").conditions[0][2]["cflags+"].push("<!@(./tools/flags.sh)"), /Unrecognized Core entry/ ],
      [ "scalar variable", (tb) => tb.variables.mom_core_sources.push("<(mom_native_uv_include)"), /Unrecognized Core entry/ ],
      [ "missing runtime unit", (tb) => { tb.variables.mom_core_sources = tb.variables.mom_core_sources.filter((x) => x !== "native/job.cpp"); }, /runtime unit/ ],
      [ "repeated source", (tb) => tb.variables.mom_core_linux_sources.push("xmrig/hw/msr/Msr.cpp"), /repeats a source/ ],
      [ "two per-ISA sources", (tb) => tb.targets.find((x) => x.target_name === "randomx_blake2b_sse41").conditions[0][1].sources.push("x.c"), /one C file/ ],
      [ "duplicate target", (tb) => tb.targets.push(tb.targets.find((x) => x.target_name === "randomx_blake2b_avx2")), /target graph/ ],
    ]) { assert.throws(() => linuxCoreUnits(editedRepo(t, edit), "/sdk/uv"), error, label); }
  });

  test("IR/direct units cache across outputs, canonical archiver is pinned, and frontdoor lowers/archives in unit order", (t) => {
    const f = cacheFixture(t, "mom cpu incremental-"), sdkInclude = mkdir(path.join(f.repo, "sdk/include"));
    f.put("native/core.cpp", "int core() { return 1; }\n"); f.put("xmrig/hash.c", "int hash() { return 2; }\n");
    const units = [{ source: "native/core.cpp", c: false, ir: false, flags: [ "-I", sdkInclude ]},
      { source: "xmrig/hash.c", c: true, ir: true, flags: [ "-flto" ]}];
    const compile = (output) => {
      mkdir(output);
      const commands = cpuCompileCommands(f.repo, output, units, { cc: process.execPath, cxx: process.execPath })
        .map((c) => ({ ...c, args: [ f.compiler, ...c.args ]}));
      return { commands, result: compileNativeObjects({ repo: f.repo, output, namespace: "linux/core", commands, environment: f.environment,
        includeRoots: cpuIncludeRoots(commands, f.repo, output), keyFiles: [ f.compiler ], jobs: 1, finalize: true, liveObjects: commands.map((c) => c.object) }) };
    };
    const outRoot = plainTempDir(t, "mom cpu out-");
    const first = compile(path.join(outRoot, "candidate-one"));
    assert.deepEqual(first.commands.map((c) => path.basename(c.object)), [ "cpu-0.o", "ir-1.o" ]);
    assert.deepEqual(first.commands.map((c) => c.timeout), [ 15 * 60 * 1000, 15 * 60 * 1000 ]);
    assert.equal(first.result.cacheMisses, 2); f.checkCount(2);
    for (const item of first.result.objects) { assert.ok(item.status === 0 && fs.existsSync(item.object)); }
    assert.equal(compile(path.join(outRoot, "candidate-two")).result.cacheHits, 2); f.checkCount(2);
    assert.ok(cpuIncludeRoots(first.commands, f.repo, outRoot).includes(sdkInclude));

    const tools = mkdir(path.join(f.repo, "toolchain")), archiver = writeFile(path.join(tools, "llvm-ar"), "#!/bin/sh\nexit 0\n", 0o755);
    const arCompiler = path.join(f.repo, "fake-icpx");
    const writeCompiler = (selected) => writeFile(arCompiler, `#!${process.execPath}\n"use strict";\n` +
      'if (process.argv.slice(2).join(" ") !== "-print-prog-name=llvm-ar") process.exit(41);\n' +
      `process.stdout.write(${JSON.stringify(selected)} + "\\n");\n`, 0o755);
    writeCompiler(archiver);
    const pin = selectCpuArchiver(arCompiler, path.join(f.repo, "archiver-query.log"));
    assertProperties(pin, { path: archiver, sha256: fileHash(archiver) });
    assert.doesNotThrow(() => verifyCpuArchiver(pin));
    fs.appendFileSync(archiver, "# replacement\n");
    assert.throws(() => verifyCpuArchiver(pin), /changed during CPU archive creation/);
    const alias = path.join(tools, "llvm-ar-alias"); fs.symlinkSync(archiver, alias);
    writeCompiler(alias);
    assert.throws(() => selectCpuArchiver(arCompiler, path.join(f.repo, "symlink-query.log")), /canonical regular executable/);
    writeCompiler("llvm-ar");
    assert.throws(() => selectCpuArchiver(arCompiler, path.join(f.repo, "relative-query.log")), /absolute canonical/);

    const frontdoor = runFrontdoor(t), coreUnits = linuxCoreUnits(repo, path.join(frontdoor.root, "uv"));
    assert.equal(frontdoor.exitCode, undefined, frontdoor.messages.join("\n"));
    assert.deepEqual(frontdoor.compileCommands.map((c) => c.command), coreUnits.map((u) => u.c ? frontdoor.cc : frontdoor.cxx));
    const lowered = frontdoor.events.filter((e) => e.command === frontdoor.cxx && e.args.includes("ir"));
    assert.equal(lowered.length, coreUnits.filter((u) => u.ir).length);
    assert.ok(lowered.every((e) => e.args.slice(0, 8).join(" ") === "-c -x ir -O3 -fPIC -fno-lto -ffunction-sections -fdata-sections"));
    const archive = frontdoor.events.find((e) => e.command === frontdoor.archiver);
    assert.deepEqual(archive?.args.slice(0, 2), [ "qcLs", path.join(frontdoor.output, "cpu-core.a") ]);
    assert.deepEqual(archive?.args.slice(2).map((file) => path.basename(file)), [ ...coreUnits.map((_, i) => `cpu-${i}.o`), "libirc.a", "libsvml.a" ]);
    const receipt = JSON.parse(fs.readFileSync(path.join(frontdoor.output, "inputs.json"), "utf8"));
    assert.ok(receipt.gpu === true && receipt.portable === true && receipt.objectSha256 === fileHash(path.join(frontdoor.output, "cpu-core.a")));
    assert.deepEqual(receipt.units, coreUnits.map((u) => u.source));
  });
});

test.describe("native object cache", () => {
  const probeSource = '#if __has_include("a.inc")\n#include "a.inc"\n#endif\nint probe() { return 1; }\n';
  const cacheTest = fixtureTests({}, cacheFixture);
  const ninjaTest = fixtureTests({ skip: !ninja && "Ninja is not installed" }, cacheFixture);
  const readReceipt = (object) => { const text = fs.readFileSync(object, "utf8"); return JSON.parse(text.slice(text.lastIndexOf('{"args":'))); };
  const cacheInventory = ({ cacheRoot }) => ({ index: fs.readFileSync(path.join(cacheRoot, "slots.json"), "utf8"), slots: fs.readdirSync(path.join(cacheRoot, "slots")).sort() });
  const seedSlot = (f) => {
    const slots = path.join(f.run(path.join(f.repo, "candidate-one")).cacheRoot, "slots"), [ id ] = fs.readdirSync(slots);
    if (!id) { throw new Error("Expected one cached object slot"); }
    return path.join(slots, id);
  };
  const linkFile = (t, target, link) => {
    try { fs.symlinkSync(target, link, "file"); return true; } catch (err) {
      if (process.platform === "win32" && err instanceof Error && "code" in err && err.code === "EPERM") { t.skip("Windows symlink privilege unavailable"); return false; }
      throw err;
    }
  };
  function checkReuse(f, options, direct = false) {
    const prefix = direct ? "direct-" : "candidate-";
    const first = f.candidate(prefix + "one", false, options), bytes = fs.readFileSync(first.object);
    assert.equal(first.cacheMisses, 1);
    if (direct) { assert.equal(first.ninja, null); } else { assert.ok(first.ninja); }
    const second = f.candidate(prefix + "two", true, options);
    if (direct) { assert.equal(second.ninja, null); }
    assert.equal(second.cacheHits, 1);
    assert.deepEqual(fs.readFileSync(second.object), bytes);
    f.checkCount(1);
    assert.deepEqual(fs.readdirSync(second.cacheRoot).filter((n) => n.startsWith(".run-") || n === ".ninja_log"), []);
  }
  function failedBatch(f, name, length, fault, command, timeout) {
    const output = path.join(f.repo, name);
    const commands = Array.from({ length }, (_, i) => {
      const entry = f.command(path.join(output, String(i)), { src: f.put(`native/edge${i}.cpp`, `int edge${i}() { return ${i}; }\n`) });
      return i === fault ? { ...entry, command, timeout } : entry;
    });
    const { objects } = f.run(output, commands, { jobs: 1, keyFiles: [ command ]});
    return { objects, report: objectFailure("GPU source build failed", objects.map((result, i) => ({ log: i + ".log", result })))?.message || "" };
  }

  test("tool lookup honors Windows environment key casing, and objectFailure formats failed/timed-out batches", () => {
    assert.equal(environmentValue({ Path: "C:\\tools" }, "PATH", "win32"), "C:\\tools");
    assert.equal(environmentValue({ Pathext: ".EXE;.COM" }, "PATHEXT", "win32"), ".EXE;.COM");
    assert.equal(environmentValue({ PATH: "C:\\tools", Path: "C:\\tools" }, "PATH", "win32"), "C:\\tools");
    assert.throws(() => environmentValue({ PATH: "C:\\first", Path: "C:\\second" }, "PATH", "win32"), /Conflicting case variants for Windows environment variable: PATH/);
    assert.equal(environmentValue({ Path: "/tools" }, "PATH", "linux"), undefined);
    assert.equal(environmentValue({ Path: "/tools" }, "Path", "linux"), "/tools");

    const ok = { status: 0, signal: null, stdout: "fine\n", stderr: "" };
    const failed = { status: 2, signal: null, stdout: "", stderr: "warning\n".repeat(4000) + "sycl/b.cpp:1: error: planted\n" };
    const timedOut = { status: null, signal: "SIGTERM", stdout: "", stderr: "", error: "spawnSync c++ ETIMEDOUT" };
    assert.equal(objectFailure("GPU source build failed", [{ log: "a.log", result: ok }]), null);
    const report = objectFailure("GPU source build failed", [{ log: "a.log", result: ok }, { log: "b.log", result: failed }, { log: "c.log", result: timedOut }])?.message || "";
    assert.match(report, /^GPU source build failed \(exit 2, signal none\): b\.log\n/u);
    assert.match(report, /sycl\/b\.cpp:1: error: planted/u);
    assert.match(report, /c\.log \(exit null, signal SIGTERM, error spawnSync c\+\+ ETIMEDOUT\)/u);
    assert.ok(!/a\.log|fine/u.test(report) && Buffer.byteLength(report) < 18000);
    for (const script of [ "native-gpu-build.js", "build-native-gpu.js", "build-native-windows-gpu.js", "build-native-application.js" ]) {
      assert.match(fs.readFileSync(path.join(__dirname, "../scripts", script), "utf8"), /objectFailure\(/u, script);
    }
  });

  ninjaTest("Ninja restores cached objects and isolates failed, unrun, and timed-out edges", (f) => {
    checkReuse(f, { finalize: true });

    const out = path.join(f.repo, "failed-batch"), other = f.put("native/other.cpp", "int other() { return 2; }\n");
    const noisy = f.put("noisy-compiler.js", 'process.stderr.write("warning\\n".repeat(300000) + "planted compiler error\\n"); process.exitCode = 41;');
    const batch = f.run(out, [ f.command(out), { ...f.command(path.join(out, "other"), { src: other }), command: noisy }], { jobs: 1, keyFiles: [ noisy ]});
    assert.ok(batch.objects[0]?.status === 0 && batch.objects[0]?.error === undefined && batch.objects[1]?.status === 41);
    assert.match(batch.objects[1]?.stderr || "", /planted compiler error\n$/u);

    const failing = f.put("failing-compiler.js", 'process.stderr.write("edge0.cpp:1: error: planted first error\\n" + "note: instantiated from here\\n".repeat(520)); process.exitCode = 41;');
    const fanOut = failedBatch(f, "fan-out", 25, 0, failing), unrun = fanOut.objects.filter((item) => item.status === null);
    assert.ok(fanOut.objects[0]?.status === 41 && unrun.length >= 12 && unrun.every((item) => item.stdout + item.stderr === ""));
    assert.match(fanOut.report, /^GPU source build failed \(exit 41, signal none\): 0\.log\n/u);
    assert.match(fanOut.report, /0\.log \(exit 41, signal none\)\n(?:Last \d+ bytes|Output)/u);
    assert.match(fanOut.report, /edge0\.cpp:1: error: planted first error/u);
    assert.equal(fanOut.report.match(/\.log \(exit null, signal none, error Ninja failed with status 1 before this edge ran\)\nFull log/gu)?.length, unrun.length);
    assert.ok(Buffer.byteLength(fanOut.report) < 24000);

    const killed = failedBatch(f, "killed", 3, 1, f.put("hanging-compiler.js", "setTimeout(() => {}, 60000);\n"), 1000);
    assert.ok(killed.objects[0]?.status === 0 && killed.objects[0]?.error === undefined && killed.objects[1]?.signal === "SIGTERM");
    assert.match(killed.objects[1]?.error || "", /ETIMEDOUT/u);
    assert.match(killed.objects[2]?.error || "", /before this edge ran$/u);
    assert.match(killed.report, /^GPU source build failed \(exit null, signal SIGTERM\): 1\.log\n/u);
  });

  cacheTest("missing Ninja preserves direct compilation and object reuse", (f) => {
    const environment = { ...f.environment };
    for (const key of Object.keys(environment)) { if ([ "PATH", "MOM_NATIVE_NINJA" ].includes(key.toUpperCase())) { delete environment[key]; } }
    environment["PATH"] = "";
    checkReuse(f, { ninja: undefined, environment }, true);
  });

  cacheTest("backdated edits, signature mismatches, and shadowing headers invalidate cached objects accurately", (f, t) => {
    f.candidate("candidate0", false, { finalize: true });
    for (const [ file, text, next ] of [[ f.source, "int kernel() { return 2; }\n", "candidate1" ], [ f.header, "#define KERNEL_VALUE 2\n", "candidate2" ]]) {
      fs.writeFileSync(file, text); fs.utimesSync(file, 1, 1);
      f.candidate(next, false, { finalize: true });
    }
    f.checkCount(3);

    const open = t.mock.method(fs, "openSync");
    const headerReads = () => open.mock.calls.filter((c) => c.arguments[0] === f.header).length;
    const mismatch = f.candidate("signature-two", false, {
      flags: [ "-DCHANGED=1" ],
      resolveDependencies(info) {
        assert.equal(headerReads(), 0);
        return buildDependencies(info.depfileText, info.repo) || [];
      },
    });
    assert.ok(mismatch.cacheMisses === 1 && headerReads() === 1);
    open.mock.restore();

    const shadowOpts = { includeRoots: [ f.include, f.repo ], finalize: true };
    f.candidate("shadow-one", false, shadowOpts);
    f.put("cstdint", "#pragma once\n");
    f.candidate("shadow-two", false, shadowOpts);
    f.checkCount(6);
  });

  cacheTest("generated sources, shared generated namespaces, and conditional __has_include probes remain cache-consistent", (f) => {
    const make = (output, headerText) => {
      const src = writeFile(path.join(output, "factory.cpp"), "int generated() { return GENERATED_VALUE; }\n");
      const header = writeFile(path.join(output, "generated.inc"), headerText);
      return f.run(output, [{ ...f.command(output, { src, name: "factory", includeRoot: output }), generatedInputs: [ header ]}], { includeRoots: [ output ]});
    };
    for (const [ name, val, hit ] of [[ "one", 1, false ], [ "two", 1, true ], [ "three", 2, false ]]) {
      assert.equal(firstObject(make(path.join(f.repo, "generated-" + name), `#define GENERATED_VALUE ${val}\n`)).cacheHit, hit, name);
    }
    f.checkCount(2);

    const probeSrc = f.put("native/probe.cpp", probeSource);
    const runProbe = (shared, name, withHeader, hit) => {
      const output = path.join(f.repo, name), probe = f.command(output, { src: probeSrc, name: "probe", includeRoot: output });
      const header = withHeader && writeFile(path.join(output, "a.inc"), "#define GENERATED_A 1\n");
      const commands = shared ? [{ ...f.command(output), generatedInputs: [ header ]}, probe ] : [ probe ];
      const result = f.run(output, commands, shared ? { includeRoots: [ output ]} : {});
      assert.deepEqual(result.objects.map((item) => item.cacheHit), commands.map(() => hit), name);
      assert.ok(fs.readFileSync(path.join(output, "probe.o")).includes(Buffer.from(withHeader ? "HAS_A_INC" : "NO_A_INC")), name);
    };
    runProbe(true, "generated-shared-one", true, false);
    runProbe(true, "generated-shared-two", true, true);
    runProbe(false, "conditional-absent", false, false);
    runProbe(false, "conditional-present", true, false);
    runProbe(false, "conditional-present-again", true, true);
  });

  cacheTest("scheduling-only, orchestrator, flag, tool, and key-file environment rules enforce strict cache identity", (f, t) => {
    const baseEnv = { ...f.environment }; delete baseEnv.CMAKE_BUILD_PARALLEL_LEVEL;
    const first = f.candidate("parallel-two", false, { environment: { ...baseEnv, CMAKE_BUILD_PARALLEL_LEVEL: "2" }});
    f.candidate("parallel-unset", true, { environment: baseEnv });
    f.checkCount(1);
    assert.ok(fs.readFileSync(first.object, "utf8").includes('"CMAKE_BUILD_PARALLEL_LEVEL":null'));
    f.candidate("semantic-env-change", false, { environment: { ...baseEnv, NATIVE_CACHE_TEST: "different" }});
    f.checkCount(2);

    const buildOrch = (runId, hit, compilerEnv = "stable") => {
      const name = "orchestrator-" + runId, output = path.join(f.repo, name), environment = { ...f.environment, NATIVE_CACHE_TEST: compilerEnv };
      for (const key of orchestratorKeys) { environment[key] = `${key}-${runId}-${output}`; }
      const before = { ...environment }, res = f.candidate(name, hit, { environment });
      assert.deepEqual(environment, before);
      return res;
    };
    const orch1 = buildOrch("one", false);
    buildOrch("two", true);
    const orch3 = buildOrch("three", false, "compiler-relevant-change");
    assert.deepEqual(readReceipt(orch1.object).env, { ...Object.fromEntries([ ...orchestratorKeys, "MOM_FORCE_REBUILD" ].map((n) => [ n, null ])), NATIVE_CACHE_TEST: "stable" });
    assert.equal(readReceipt(orch3.object).env.NATIVE_CACHE_TEST, "compiler-relevant-change");

    f.candidate("flag-change", false, { flags: [ "-DTEST_FLAG=1" ]});
    f.put("fake-compiler.js", fs.readFileSync(f.compiler, "utf8") + "\n// tool identity changed\n", 0o755);
    f.candidate("tool-change", false);

    const keyFile = f.put("sdk/plugin.bc", "plugin bytes one");
    f.candidate("key-one", false, { keyFiles: [ keyFile ]});
    f.candidate("key-two", true, { keyFiles: [ keyFile ]});
    fs.writeFileSync(keyFile, "plugin bytes two");
    f.candidate("key-three", false, { keyFiles: [ keyFile ]});
    assert.throws(() => f.run(path.join(f.repo, "key-missing"), undefined, { keyFiles: [ path.join(f.repo, "sdk/missing.bc") ]}), /Native key file/);
    const changing = f.put("sdk/changing.bc", "before compile");
    assert.throws(() => f.run(path.join(f.repo, "key-midcompile"), undefined,
      { keyFiles: [ changing ], environment: { ...f.environment, NATIVE_CACHE_MUTATE_KEY: changing }}), /key files changed during compilation/);

    const alias = path.join(f.repo, "sdk/plugin-alias.bc");
    if (linkFile(t, keyFile, alias)) {
      assert.throws(() => f.run(path.join(f.repo, "key-symlink"), undefined, { keyFiles: [ alias ]}), /Native key file/);
    }
  });

  cacheTest("corrupt/missing slot state rebuilds safely while symlinked cache objects fail closed", (f, t) => {
    const slot = seedSlot(f);
    fs.writeFileSync(path.join(slot, "object.o"), "corrupt");
    f.candidate("candidate-two", false);
    fs.unlinkSync(path.join(slot, "state.json"));
    f.candidate("candidate-three", false);
    f.checkCount(3);

    const target = f.put("outside-object", "preserve me"), object = path.join(slot, "object.o");
    fs.unlinkSync(object);
    if (!linkFile(t, target, object)) { return; }
    assert.throws(() => f.run(path.join(f.repo, "candidate-four")), /symlink|regular file|cache artifact/i);
    assert.equal(fs.readFileSync(target, "utf8"), "preserve me");
  });

  cacheTest("cache disable, MOM_FORCE_REBUILD, Windows/sibling path rewriting, and graph pruning preserve exact slot invariants", (f) => {
    const coldOpts = { environment: { ...f.environment, MOM_NATIVE_CACHE: "0" }, finalize: true, liveObjects: []};
    const cold = f.candidate("cold", false, coldOpts);
    assert.ok(cold.cacheHits === 0 && fs.existsSync(cold.object));
    assert.ok(!fs.existsSync(path.join(cold.cacheRoot, "slots")) || fs.readdirSync(path.join(cold.cacheRoot, "slots")).length === 0);

    const seeded = f.run(path.join(f.repo, "seeded")), before = cacheInventory(seeded);
    f.candidate("cold-finalize", false, coldOpts);
    assert.deepEqual(cacheInventory(seeded), before);

    f.candidate("force-zero", true, { finalize: true, environment: { ...f.environment, MOM_FORCE_REBUILD: "0" }});
    const invBefore = cacheInventory(seeded);
    const forced = f.candidate("force-one", false, { finalize: true, environment: { ...f.environment, MOM_FORCE_REBUILD: "1" }, liveObjects: []});
    assert.deepEqual(cacheInventory(seeded), invBefore);
    assert.equal(readReceipt(forced.object).env["MOM_FORCE_REBUILD"], null);
    assert.throws(() => f.run(path.join(f.repo, "force-invalid"), undefined, { environment: { ...f.environment, MOM_FORCE_REBUILD: "yes" }}), /MOM_FORCE_REBUILD must be 0 or 1/);

    const winOut = mkdir(path.join(f.repo, "windows candidate")), winObj = path.join(winOut, "kernel.obj"), winDep = path.join(winOut, "kernel.d");
    const winRes = f.run(winOut, [{ command: f.compiler, source: f.source, object: winObj, depfile: winDep, dependencyFormat: "nmake",
      args: [ "-I", f.include, "-Xclang", "-dependency-file", "-Xclang", winDep, "-Xclang", "-MT", "-Xclang", winObj, "-Xclang", "-MV", "-Fo" + winObj, "-c", f.source ]}],
    { resolveDependencies: ({ command, depfileText }) => { assert.equal(command.depfile, winDep); assert.match(depfileText, /kernel\.obj/); return [ f.source, f.header ]; } });
    assert.ok(firstObject(winRes).status === 0 && fs.existsSync(winObj) && fs.existsSync(winDep));

    const sibOut = path.join(f.repo, "native-out"), sibSdk = mkdir(path.join(f.repo, "native-out-sdk/include"));
    const sibObj = path.join(sibOut, "kernel.o"), sibDep = path.join(sibOut, "kernel.d");
    const sibWin = sibOut.replaceAll(path.sep, "\\") + "-sdk\\include", winGen = sibOut.replaceAll(path.sep, "\\");
    const sibRes = f.run(sibOut, [{ command: f.compiler, source: f.source, object: sibObj, depfile: sibDep,
      args: [ "-isystem" + sibSdk, "--sdk-root=" + sibSdk, "-imsvc" + sibWin, "--windows-sdk=" + sibWin,
        "-I" + sibOut, "-I", sibOut, "--generated-root=" + sibOut, "-include" + winGen, "--windows-generated=" + winGen,
        "-MF", sibDep, "-c", f.source, "-o", sibObj ]}],
    { includeRoots: [ sibOut ], resolveDependencies: (input) => [ input.command.source, f.header ]});
    const genRoot = path.join(sibRes.cacheRoot, "generated");
    assert.deepEqual(readReceipt(sibObj).args.slice(0, 10), [ "-isystem" + sibSdk, "--sdk-root=" + sibSdk,
      "-imsvc" + sibWin, "--windows-sdk=" + sibWin, "-I" + genRoot, "-I", genRoot,
      "--generated-root=" + genRoot, "-include" + genRoot, "--windows-generated=" + genRoot ]);
  });

  cacheTest("finalizing a graph prunes removed object slots without pruning intermediate batches", (f) => {
    const g1 = path.join(f.repo, "graph-one"), g2 = path.join(f.repo, "graph-two"), src2 = f.put("native/other.cpp", "int other() { return 2; }\n");
    const gFirst = f.run(g1, [ f.command(g1), f.command(g1, { src: src2, name: "other" }) ]), slotsDir = path.join(gFirst.cacheRoot, "slots");
    assert.equal(fs.readdirSync(slotsDir).length, 2);
    f.run(g2, [ f.command(g2) ], { finalize: false });
    assert.equal(fs.readdirSync(slotsDir).length, 2);
    const factory = f.command(g2, { src: src2, name: "factory" });
    f.run(g2, [ factory ], { finalize: true, liveObjects: [ path.join(g2, "kernel.o"), factory.object ]});
    assert.equal(fs.readdirSync(slotsDir).length, 2);
    assert.ok(!fs.readdirSync(slotsDir).some((n) => fs.readFileSync(path.join(slotsDir, n, "state.json"), "utf8").includes("other.o")));
  });

  test("Ninja graph and manifest safely handle dollar, hash and colon in repository paths", { skip: process.platform === "win32" }, (t) => {
    const f = cacheFixture(t, "mom native $#: object cache-"), output = path.join(f.repo, "candidate");
    const result = f.run(output, [ f.command(output) ], { resolveDependencies: (input) => [ input.command.source, f.header ]});
    assert.ok(firstObject(result).status === 0 && fs.existsSync(firstObject(result).object));
  });
});
