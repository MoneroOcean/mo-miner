"use strict";

// Build the native-only AMD compiler component from pinned Git objects, not a mutable
// working tree. The same maintained patches supply its resource/lifetime policy.
const fs = require("node:fs"), path = require("node:path");
const { runProducerCli, checkBuild, hasExactBuildFields, buildPathsOverlap, fileHash, sourceInputs,
  verifySourceInputs, readBuildText, readBuildJson, readBuildJsonSnapshot, buildFileInputs, completeBuildInputs,
  nativeBuildJobs, sdkProbe, cmakeTargets, validJobs, requireLinuxBuild, verifyHashes, cmakeCompileDepfiles,
  isSha256, absolutePath, writeJsonExclusive } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const syclSdk = () => require("./build-native-sycl-sdk");
const { lldInputs } = require("./native-jit-link");
const { isStaticArchive } = require("./native-audit");
const { requireLinuxSysroot, linuxSysrootRecord, verifyLinuxSysrootRecord } = require("./native-linux-sysroot"),
  { revision } = require("./pins").selectPin("git", "rocmLlvm");
const patches = [ "runtime/rocm-comgr-llvm21.patch", "runtime/rocm-comgr-resources.patch" ];
const recipeFiles = [ "scripts/build-native-comgr-sdk.js", "scripts/build-native-sycl-sdk.js", "scripts/build-source-inputs.js",
  "scripts/build-environment.js", "scripts/native-jit-link.js", "scripts/native-audit.js", "scripts/native-linux-sysroot.js", ...patches ];

/** Read and rehash the exact completed source producer, never copy an archive into a fake SDK prefix or restamp stale
 * provenance. Dependency paths are explicit local build inputs; no recursive SDK/cache discovery, tool execution,
 * driver initialization or downloads. @param {string} receipt */
function comgrSdkInputs(receipt) {
  if (!path.isAbsolute(receipt)) { throw new Error("COMGR receipt must be absolute"); }
  const { value: record, sha256: receiptSha } = readBuildJsonSnapshot(receipt);
  const root = path.dirname(fs.realpathSync(receipt)), repo = path.resolve(__dirname, "..");
  const archive = path.join(root, "build/libamd_comgr.a"), header = path.join(root, "build/include/amd_comgr.h");
  checkBuild(record?.version === 1 && record.revision === revision && record.llvmVersion === "21.1.8" &&
    record.buildOnly === true && record.publicationQualified === false && record.archive === archive && record.header === header &&
    record.license === path.join(root, "source/amd/comgr/LICENSE.txt") && record.notices === path.join(root, "source/amd/comgr/NOTICES.txt") &&
    record.sdkRoots && hasExactBuildFields(record.sdkRoots, [ "device", "lld", "llvm" ]) &&
    !Object.values(record.sdkRoots).some(value => typeof value !== "string" || !path.isAbsolute(value) || fs.realpathSync(value) !== value),
  "Invalid pinned source COMGR receipt");
  verifyLinuxSysrootRecord(record.sysroot, "COMGR SDK");
  checkBuild(fs.realpathSync(archive) === archive && fs.realpathSync(header) === header && isStaticArchive(archive) &&
    fileHash(archive) === record.sha256 && fileHash(header) === record.headerSha256,
  "COMGR archive/header differs from its producer receipt");
  const recipe = sourceInputs(repo, [], recipeFiles), snapshot = path.join(root, "source");
  verifySourceInputs(record.recipe, recipe, "COMGR producer recipe");
  const source = sourceInputs(snapshot, [ "amd/comgr" ], []);
  verifySourceInputs(record.sourceState, source, "COMGR patched source");
  /** @type {Record<string, string>} */
  const files = { [receipt]: receiptSha, [archive]: record.sha256, [header]: record.headerSha256 };
  for (const group of [ record.sdkInputs, record.dependencies ]) {
    checkBuild(group && typeof group === "object" && !Array.isArray(group) && Object.keys(group).length && Object.keys(group).length <= 4096,
      "Missing or excessive COMGR SDK dependency receipt");
    for (const [ file, sha ] of Object.entries(group)) {
      checkBuild(path.isAbsolute(file) && isSha256(sha) && fileHash(file) === sha,
        "COMGR SDK dependency changed: " + file);
      files[file] = sha;
    }
  }
  for (const [ file, sha ] of Object.entries(source.files)) { files[path.join(snapshot, file)] = sha; }
  // The recipe was verified above by its identity; consumers recheck these files by their bytes.
  for (const file of Object.keys(recipe.graph)) { files[path.join(repo, file)] = fileHash(path.join(repo, file)); }
  if (fileHash(receipt) !== receiptSha) { throw new Error("COMGR receipt changed during admission"); }
  return { archive, header, receipt, llvmVersion: record.llvmVersion,
    roots: /** @type {{llvm: string, lld: string, device: string}} */ (record.sdkRoots), files };
}

/** The embedded HIPRTC builtins and AdaptiveCpp translator must consume the same SDKs.
 * @param {ReturnType<typeof comgrSdkInputs> | undefined} component
 * @param {string} llvm @param {string} lld @param {string} bitcode @param {string} version */
function verifyComgrSdkSelection(component, llvm, lld, bitcode, version) {
  checkBuild(component && component.llvmVersion === version && component.roots.llvm === fs.realpathSync(llvm) &&
    component.roots.lld === fs.realpathSync(lld) && path.join(component.roots.device, "amdgcn/bitcode") === fs.realpathSync(bitcode),
  "COMGR and AdaptiveCpp must use the same LLVM/LLD/device SDKs");
}



/** Literal commands only. The private source/build/install roots cannot overwrite source
 * or SDK inputs; no configure step may select a shared runtime or run a GPU workload.
 * @param {string} source @param {string} llvm @param {string} lld @param {string} device
 * @param {string} output @param {number} jobs @param {{cc: string, cxx: string}} [selectedHostCompilers] */
function comgrSdkPlan(source, llvm, lld, device, output, jobs, selectedHostCompilers) {
  ensure([ source, llvm, lld, device, output ].every(absolutePath) && validJobs(jobs),
    "Native COMGR needs absolute source/SDK/output roots and jobs in 1..16");
  const { selectHostCompilers, compilerEnvironment } = syclSdk();
  const hostCompilers = selectHostCompilers(llvm, selectedHostCompilers), repo = path.resolve(__dirname, "..");
  for (const input of [ source, llvm, lld, device, repo, ...Object.values(hostCompilers) ]) {
    if (buildPathsOverlap(input, output)) { throw new Error("COMGR output must not enter or enclose source, SDK or compiler inputs"); }
  }
  const snapshot = path.join(output, "source"), build = path.join(output, "build"), archive = path.join(output, "source.tar");
  const header = path.join(llvm, "lib/clang/21/include/opencl-c.h");
  return { snapshot, build, archive, header, commands: [
    [ "git", "--no-optional-locks", "-C", source, "archive", "--format=tar", "--prefix=amd/comgr/", "--output=" + archive, revision + ":amd/comgr" ],
    [ "tar", "--extract", "--file", archive, "--directory", snapshot, "--no-same-owner", "--no-same-permissions" ],
    ...patches.map(file => [ "git", "--no-optional-locks", "-C", snapshot, "apply", "--check", path.join(repo, file) ]),
    [ "cmake", "-S", path.join(snapshot, "amd/comgr"), "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
      "-DCMAKE_C_COMPILER=" + hostCompilers.cc, "-DCMAKE_CXX_COMPILER=" + hostCompilers.cxx,
      "-DCMAKE_INSTALL_PREFIX=" + path.join(output, "install"), "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
      "-DCMAKE_C_FLAGS=", "-DCMAKE_CXX_FLAGS=", "-DCMAKE_EXE_LINKER_FLAGS=",
      "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -ffunction-sections -fdata-sections",
      "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -ffunction-sections -fdata-sections",
      "-DLLVM_DIR=" + path.join(llvm, "lib/cmake/llvm"), "-DClang_DIR=" + path.join(llvm, "lib/cmake/clang"),
      "-DLLD_DIR=" + path.join(lld, "lib/cmake/lld"), "-DAMDDeviceLibs_DIR=" + path.join(device, "lib/cmake/AMDDeviceLibs"),
      "-DCOMGR_OPENCL_C_HEADER=" + header, "-DCOMGR_BUILD_SHARED_LIBS=OFF", "-DCOMGR_EMBEDDED_RESOURCES=ON",
      "-DLLVM_LINK_LLVM_DYLIB=OFF", "-DCOMGR_DISABLE_SPIRV=ON", "-DBUILD_TESTING=OFF", "-DCMAKE_DISABLE_FIND_PACKAGE_ROCM=ON" ],
    cmakeTargets("cmake", build, jobs, "amd_comgr", "--", "-d", "keepdepfile"),
  ], hostCompilers, compilerEnvironment: compilerEnvironment(hostCompilers) };
}

/** The pinned SDK's CMake registry supplies device-library membership. Do not evaluate CMake text in JS or scan
 * unrelated SDKs; every literal imported bitcode file gets a content hash. @param {string} root */
function comgrDeviceInputs(root) {
  if (!absolutePath(root)) { throw new Error("AMD device-library root must be absolute"); }
  const config = path.join(root, "lib/cmake/AMDDeviceLibs/AMDDeviceLibsConfig.cmake"), text = readBuildText(config, 1 << 20);
  const names = [ ...text.matchAll(/IMPORTED_LOCATION "\$\{AMD_DEVICE_LIBS_PREFIX\}\/amdgcn\/bitcode\/([A-Za-z0-9_.-]+\.bc)"/g) ].map(match => match[1] || "");
  if (names.length < 5 || names.length > 256 || new Set(names).size !== names.length ||
      ![ "ocml.bc", "ockl.bc", "opencl.bc", "hip.bc", "asanrtl.bc" ].every(name => names.includes(name)) ||
      names.some(name => name.startsWith(".") || name.includes(".."))) { throw new Error("Incomplete or ambiguous AMD device-library imports"); }
  return buildFileInputs([ config, ...names.map(name => path.join(root, "amdgcn/bitcode", name)) ]);
}

/** CMake emits absolute outputs in some versions and relative outputs in others. Admit either spelling only inside this
 * exact build tree, never paths supplied by Make expansion. @param {string} build @param {unknown} entries */
function comgrDependencies(build, entries) {
  return cmakeCompileDepfiles(build, entries, 10, 128, {
    graph: "Invalid COMGR compiler dependency graph", path: "Invalid COMGR object dependency path",
    leaves: "COMGR object leaves its build tree", duplicate: "Duplicate COMGR object dependencies",
  });
}

/** Build only a fresh private component; no host installation, downloads, GPU queries or VM.
 * The caller must enforce a host memory/swap envelope, just as for the other SDK producers.
 * @param {string} source @param {string} llvm @param {string} lld @param {string} device
 * @param {string} output @param {NodeJS.ProcessEnv} [environment] @param {{cc: string, cxx: string}} [selectedHostCompilers] */
function buildComgrSdk(source, llvm, lld, device, output, environment = process.env, selectedHostCompilers) {
  requireLinuxBuild(environment, "Native COMGR compilation");
  if (!absolutePath(output) || fs.existsSync(output)) { throw new Error("Select a new COMGR output; existing SDKs/evidence are never overwritten"); }
  // Resolve aliases before the containment check; an output-parent symlink cannot enter an SDK.
  const roots = [ source, llvm, lld, device ].map(root => { if (!absolutePath(root)) { throw new Error("SDK roots must be absolute"); } return fs.realpathSync(root); });
  const destination = path.join(fs.realpathSync(path.dirname(output)), path.basename(output));
  const plan = comgrSdkPlan(roots[0] || "", roots[1] || "", roots[2] || "", roots[3] || "", destination,
    nativeBuildJobs(environment), selectedHostCompilers);
  const repo = path.resolve(__dirname, ".."), canonicalHostCompilers = Object.values(plan.hostCompilers).map(file => fs.realpathSync(file));
  if ([ ...roots, repo, ...canonicalHostCompilers ].some(input => buildPathsOverlap(input, destination))) { throw new Error("COMGR output overlaps a canonical source, SDK or compiler input"); }
  const { sdkStage, sdkHostEnvironment, verifyCompilerEnvironment, hostCompilerEvidence } = syclSdk();
  const env = sdkHostEnvironment(environment, plan.hostCompilers), sysroot = requireLinuxSysroot(env);
  verifyCompilerEnvironment(plan.hostCompilers, env);
  // Git-object selection must not inherit an unrelated process's checkout/index override.
  for (const key of Object.keys(env).filter(name => /^GIT_(?:DIR|WORK_TREE|INDEX_FILE|OBJECT_DIRECTORY|ALTERNATE_OBJECT_DIRECTORIES|CONFIG.*)$/.test(name))) { delete env[key]; }
  // A partial LLVM clone may lazy-fetch huge unrelated trees even for an archive pathspec.
  // Select the component tree directly and fail for missing objects, never fetch implicitly.
  env["GIT_NO_LAZY_FETCH"] = "1"; env["GIT_TERMINAL_PROMPT"] = "0"; env["GIT_OPTIONAL_LOCKS"] = "0";
  const recipe = sourceInputs(repo, [], recipeFiles);
  fs.mkdirSync(destination); fs.mkdirSync(plan.snapshot);
  const probe = sdkProbe(destination, env, "Native COMGR input query failed: ");
  /** @param {string} command @param {string[]} args @param {string} name */
  const query = (command, args, name) => probe(command, args, name + ".log").trim();
  const [ selectedSource = "", selectedLlvm = "", selectedLld = "", selectedDevice = "" ] = roots;
  if (query("git", [ "--no-optional-locks", "-C", selectedSource, "rev-parse", revision + "^{commit}" ], "revision") !== revision) { throw new Error("Missing pinned COMGR Git revision"); }
  const version = query(path.join(selectedLlvm, "bin/llvm-config"), [ "--version" ], "llvm-version");
  if (version !== "21.1.8") { throw new Error("Native COMGR requires the matching reviewed LLVM/Clang 21.1.8 SDK"); }
  const clangVersion = query(path.join(selectedLlvm, "bin/clang"), [ "--version" ], "clang-version");
  if (!/\bclang version 21\.1\.8\b/.test(clangVersion)) { throw new Error("COMGR Clang version differs from its selected LLVM SDK"); }
  const { inputs: hostCompilerInputs, versions: compilerVersions } = hostCompilerEvidence(plan.hostCompilers, query);
  const sdkInputs = { ...comgrDeviceInputs(selectedDevice), ...buildFileInputs([
    ...[ "clang", "clang++", "llvm-config" ].map(name => path.join(selectedLlvm, "bin", name)), plan.header,
    path.join(path.dirname(plan.header), "opencl-c-base.h"), ...lldInputs(selectedLld, version) ]), ...hostCompilerInputs };
  writeJsonExclusive(path.join(destination, "plan.json"), { revision, version, hostCompilers: plan.hostCompilers,
    hostCompilerInputs, compilerEnvironment: plan.compilerEnvironment, compilerVersions, commands: plan.commands, sdkInputs, recipe });
  /** @type {ReturnType<typeof sourceInputs> | undefined} */ let sourceState;
  const startedAt = Date.now();
  for (const [ index, command ] of plan.commands.entries()) {
    console.log("[native-comgr] stage " + index);
    sdkStage(command, path.join(destination, "stage-" + index + ".log"), env);
    // Check and apply each patch before checking the next; both touch the compiler TU.
    if (index >= 2 && index < 2 + patches.length) {
      sdkStage(command.filter(arg => arg !== "--check"), path.join(destination, "apply-" + index + ".log"), env);
      if (index === 1 + patches.length) {
        sourceState = sourceInputs(plan.snapshot, [ "amd/comgr" ], []);
        writeJsonExclusive(path.join(destination, "source-inputs-before.json"), { startedAt, sourceState });
      }
    }
  }
  const archive = path.join(plan.build, "libamd_comgr.a"), header = path.join(plan.build, "include/amd_comgr.h");
  if (!isStaticArchive(archive)) { throw new Error("COMGR output is not a regular static archive"); }
  verifyHashes(sdkInputs, "COMGR SDK input changed during compilation: ");
  verifySourceInputs(recipe, sourceInputs(repo, [], Object.keys(recipe.graph)), "COMGR SDK recipe");
  if (!sourceState) { throw new Error("Missing patched COMGR source receipt"); }
  verifySourceInputs(sourceState, sourceInputs(plan.snapshot, [ "amd/comgr" ], []), "Patched COMGR source");
  const dependencies = completeBuildInputs(comgrDependencies(plan.build, readBuildJson(path.join(plan.build, "compile_commands.json"))), repo, destination, startedAt, sdkInputs);
  writeJsonExclusive(path.join(destination, "result.json"), { version: 1, revision, llvmVersion: version, archive,
    sdkRoots: { llvm: selectedLlvm, lld: selectedLld, device: selectedDevice }, hostCompilers: plan.hostCompilers, hostCompilerInputs, compilerVersions,
    sha256: fileHash(archive), bytes: fs.statSync(archive).size, header, headerSha256: fileHash(header), sourceState, sdkInputs, dependencies, recipe,
    license: path.join(plan.snapshot, "amd/comgr/LICENSE.txt"), notices: path.join(plan.snapshot, "amd/comgr/NOTICES.txt"),
    sysroot: linuxSysrootRecord(sysroot), buildOnly: true, publicationQualified: false,
    scope: "Complete pinned COMGR source snapshot + maintained LLVM21/static-resource patches. Static component build only; full SDK provisioning/provenance, application integration, JIT/GPU/performance and Windows qualification remain separate gates." });
  console.log("[native-comgr] Built " + archive + "; NOT executed or publication-qualified.");
}

const api = { revision, patches, recipeFiles, comgrSdkInputs, verifyComgrSdkSelection,
  comgrSdkPlan, comgrDeviceInputs, comgrDependencies, buildComgrSdk };
Object.assign(exports, api);
module.exports = api;

runProducerCli(require.main === module, "Native COMGR build failed", ([ source, llvm, lld, device, output, cc, cxx, ...extra ]) => {
  ensure(source && llvm && lld && device && output && !extra.length && Boolean(cc) === Boolean(cxx),
    "Usage: build-native-comgr-sdk.js /ROCm-LLVM-Git /LLVM21 /LLD21 /AMD-device-libs /new-output [/host-cc /host-cxx]");
  buildComgrSdk(source, llvm, lld, device, output, process.env, cc && cxx ? { cc, cxx } : undefined);
});
