"use strict";

// Shared admission for the small installed DPC++/CUDA input handoff. CI owns tar
// transport and provisioning; local and CI callers use this same producer/auditor.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { isDeepStrictEqual } = require("node:util");
const { buildScopes, hasBuildScope, commandSucceeded, isPlainFile, isPlainDirectory, existingEntry, boundedInteger,
  checkCommand, checkBuild, hasExactBuildFields, fileHash, scriptIdentity, readBuildJson, readBuildJsonSnapshot,
  isRecord, isSha256, writeJsonExclusive } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { pins: dpcppPins, sdkIdentity: dpcppSdkIdentity } = require("./native-dpcpp-pins");
const { sdkSourceFiles } = require("./prepare-native-sdk-sources");
const { verifyNvrtcArchives } = require("./fetch-native-sdk-sources"),
  { nvrtcSdkInputs } = require("./prepare-native-nvrtc-sdk"),
  { nvrtcCohortInfo } = require("./probe-static-nvrtc"),
  { cudaHeaderInputs } = require("./native-jit-headers"),
  { cudaImageInputs } = require("./native-cuda-images"),
  ciLinuxSources = require("./native-ci-linux-sources");
const { isStaticArchive } = require("./native-audit"),
  { canonicalExecutable, jsonHash, runNode, extractState, packListedState, sortedMembers, safeRelative,
    temp } = require("./native-ci-job");

const repo = path.resolve(__dirname, "..");
const installer = path.join(repo, "scripts/install-dev.sh"), consumer = path.join(repo, "scripts/build-native-dpcpp-sdk.js");
const scope = "Pinned DPC++ compiler plus CUDA 12.9 headers, nvcc configure probe and ptxas/fatbinary inputs, CUDART and libdevice; exact static CUDA archives are carried for the source-built ACPP runtime, which is built separately.";
const cudaPackageNames = [ "cuda-cudart-12-9", "cuda-cudart-dev-12-9", "cuda-nvml-dev-12-9" ];

/** @typedef {import("./native-ci-linux-sources").LinuxPreparedSources & {sourceName:string,sourceTar?:string}} DpcppPreparedLinuxSourceState */
/** @typedef {{workspaceRoot?:string,name:string,root:string,dpcppRoot:string,cudaRoot:string,manifest:string,cudaVersionEvidence:string,cudaProbeEvidence:string,
 * cudaCmakeSource:string,cudaCmakeBuild:string,cudaCmakeLists:string,cudaCmakeEvidence:string,linux:DpcppPreparedLinuxSourceState}} DpcppCudaInputState */
/** @typedef {{kind:"prepared-receipts",workspaceRoot:string,fetchReceipt:{path:string,sha256:string},linuxPreparation:{path:string,sha256:string},
 * compilerPreparation:{path:string,sha256:string}}} PreparedDpcppCudaSourceOrigin */
/** @typedef {string|{kind:"source-tar",sha256:string}|PreparedDpcppCudaSourceOrigin} DpcppCudaSourceOrigin */

/** @param {string} root @param {string} cudaCmakeBuild @param {string} probe */
function dpcppCudaOutputs(root, cudaCmakeBuild, probe) {
  const cudaCmakeSource = path.join(root, "cuda-cmake-probe");
  return { root, name: path.basename(root), dpcppRoot: path.join(root, "dpcpp"), cudaRoot: path.join(root, "cuda"),
    manifest: path.join(root, "inputs.json"), cudaVersionEvidence: path.join(root, "cuda-nvcc-version.txt"),
    cudaProbeEvidence: path.join(root, probe), cudaCmakeSource, cudaCmakeBuild,
    cudaCmakeLists: path.join(cudaCmakeSource, "CMakeLists.txt"), cudaCmakeEvidence: path.join(root,
      "cuda-cmake-probe.json") };
}

/** Stage the SDK without changing its compiler alias chain. Selected-input admission still rejects aliases that escape
 * the staged root. @param {string} sourceRoot @param {string} outputRoot */
function copyDpcppBuildInputs(sourceRoot, outputRoot) {
  ensure(path.isAbsolute(sourceRoot) && path.isAbsolute(outputRoot) && fs.realpathSync(sourceRoot) === sourceRoot &&
    fs.statSync(sourceRoot).isDirectory() && path.resolve(outputRoot) === outputRoot &&
    fs.realpathSync(path.dirname(outputRoot)) === path.dirname(outputRoot) && !existingEntry(outputRoot) &&
    sourceRoot !== outputRoot && !outputRoot.startsWith(sourceRoot + path.sep) && !sourceRoot.startsWith(outputRoot + path.sep),
  "DPC++ SDK copy needs canonical disjoint roots and a fresh output");
  fs.cpSync(sourceRoot, outputRoot, { recursive: true, errorOnExist: true, force: false, verbatimSymlinks: true });
}

/** Resolve the bounded CUDA input closure used by DPC++ and the source-built ACPP CUDA backend.
 * Follow package symlinks only inside the pinned SDK root; omit install-dev's external NVRTC header link.
 * @param {string} sourceRoot @param {string} outputRoot */
function copyCudaBuildInputs(sourceRoot, outputRoot) {
  const root = fs.realpathSync(sourceRoot);
  /** @type {Array<{path:string,target:string}>} */ const excluded = [];
  ensure(root === sourceRoot && fs.lstatSync(sourceRoot).isDirectory() && !existingEntry(outputRoot),
    "CUDA input copy requires the exact original SDK root and a new output");
  /** @param {string} relative @param {Set<string>} ancestors */
  function copy(relative, ancestors = new Set()) {
    if (!safeRelative(relative)) { throw new Error("Unsafe CUDA input path"); }
    const source = path.join(sourceRoot, ...relative.split("/")), destination = path.join(outputRoot, ...relative.split("/")), link = fs.lstatSync(source);
    if (link.isSymbolicLink()) {
      const target = fs.realpathSync(source), rel = path.relative(root, target);
      // install-dev adds only this NVRTC header as a link to its separate runtime package.
      if (relative === "include/nvrtc.h" && target === "/opt/mom/nvrtc-13.3.33/include/nvrtc.h") {
        excluded.push({ path: relative, target }); return;
      }
      if (path.isAbsolute(rel) || rel === ".." || rel.startsWith(".." + path.sep)) { throw new Error("CUDA input symlink escapes the pinned SDK: " + relative); }
    }
    const real = fs.realpathSync(source), stat = fs.statSync(real), rel = path.relative(root, real);
    if (path.isAbsolute(rel) || rel === ".." || rel.startsWith(".." + path.sep)) { throw new Error("CUDA input escaped its SDK root: " + relative); }
    if (stat.isDirectory()) {
      if (ancestors.has(real)) { throw new Error("CUDA input directory symlink cycle: " + relative); }
      fs.mkdirSync(destination, { recursive: true, mode: 0o755 });
      const next = new Set(ancestors); next.add(real);
      for (const name of fs.readdirSync(real).sort()) { copy(relative + "/" + name, next); }
    } else if (stat.isFile()) {
      fs.mkdirSync(path.dirname(destination), { recursive: true, mode: 0o755 });
      fs.copyFileSync(real, destination, fs.constants.COPYFILE_EXCL);
      fs.chmodSync(destination, stat.mode & 0o755);
    } else { throw new Error("CUDA input is not a regular file or directory: " + relative); }
  }
  fs.mkdirSync(outputRoot, { mode: 0o755 });
  for (const relative of [ "bin/nvcc", "bin/nvcc.profile", "bin/ptxas", "bin/fatbinary", "include", "nvvm/libdevice/libdevice.10.bc", "lib64/libcudart.so",
    "lib64/libcudart_static.a", "lib64/libculibos.a" ]) { copy(relative); }
  return excluded;
}

/** Retain a bounded package-owned copyright body without substituting another package's terms.
 * @param {{root:string}} state @param {string} packageName @param {string} packageVersion
 * @returns {{package:string,version:string,sourcePath:string,path:string,sha256:string,resolvedSourcePath?:string,ownershipPath?:string}} */
function capturePackageCopyright(state, packageName, packageVersion) {
  ensure(/^[a-z0-9][a-z0-9+.-]{1,100}$/.test(packageName) && /^[A-Za-z0-9:.+~-]{1,128}$/.test(packageVersion),
    "Invalid package copyright identity");
  const sourcePath = "/usr/share/doc/" + packageName + "/copyright", destination = path.join(state.root, "licenses", packageName, "copyright"),
    real = fs.realpathSync(sourcePath), sourceStat = fs.statSync(real);
  ensure(real.startsWith("/usr/share/doc/") && sourceStat.isFile() && sourceStat.size >= 1 && sourceStat.size <= (2 << 20),
    "Installed package copyright file is absent, escaped or excessive");
  const ownershipPath = fs.lstatSync(path.dirname(sourcePath)).isSymbolicLink() ? path.dirname(sourcePath) : sourcePath;
  const owner = spawnSync("/usr/bin/dpkg-query", [ "-S", ownershipPath ], { encoding: "utf8", timeout: 30000, maxBuffer: 1 << 20 });
  if (!commandSucceeded(owner) ||
      !owner.stdout.trim().split(/\r?\n/).some(line => line === packageName + ": " + ownershipPath ||
        line === packageName + ":amd64: " + ownershipPath)) {
    throw new Error("Copyright path is not owned by the selected installed package: " + packageName, { cause: owner.error });
  }
  fs.mkdirSync(path.dirname(destination), { recursive: true, mode: 0o755 });
  fs.copyFileSync(sourcePath, destination, fs.constants.COPYFILE_EXCL);
  const sha256 = fileHash(sourcePath);
  if (fileHash(destination) !== sha256) { throw new Error("Copied copyright data differs from its installed package source"); }
  return { package: packageName, version: packageVersion, sourcePath, path: destination, sha256,
    ...(real !== sourcePath ? { resolvedSourcePath: real, ownershipPath } : {}) };
}

/** Check every selected CUDA package's transported terms, not just CUDART's similar text. Package-owned doc-directory
 * aliases are captured at origin and retained as data only. @param {{root:string}} state
 * @param {Record<string,string>} packages @param {ReturnType<typeof capturePackageCopyright>[]} notices */
function auditCudaPackageCopyrights(state, packages, notices) {
  if (!Array.isArray(notices) || notices.length !== cudaPackageNames.length) { throw new Error("CUDA package copyrights are incomplete"); }
  for (const [ index, row ] of notices.entries()) {
    const name = cudaPackageNames[index];
    if (!name) { throw new Error("Unexpected CUDA package copyright"); }
    const sourcePath = "/usr/share/doc/" + name + "/copyright",
      destination = path.join(state.root, "licenses", name, "copyright"), alias = row?.resolvedSourcePath !== undefined,
      stat = existingEntry(destination);
    ensure(hasExactBuildFields(row, [ "package", "version", "sourcePath", "path", "sha256", ...(alias ? [ "resolvedSourcePath", "ownershipPath" ] : []) ]) &&
      row.package === name && row.version === packages[name] && row.sourcePath === sourcePath && row.path === destination &&
      /^[a-f0-9]{64}$/.test(row.sha256 || "") && stat && isPlainFile(stat) &&
      fs.realpathSync(destination) === destination && stat.size >= 1 && stat.size <= (2 << 20) && fileHash(destination) === row.sha256 &&
      (!alias || (typeof row.resolvedSourcePath === "string" && row.resolvedSourcePath.startsWith("/usr/share/doc/") &&
        path.normalize(row.resolvedSourcePath) === row.resolvedSourcePath && row.ownershipPath === path.dirname(sourcePath))),
    "CUDA package copyright path, identity or body is missing or changed: " + name);
  }
}

/** A configure-only probe proves the pruned root satisfies the actual CMake CUDA package contract. */
function cudaToolkitProbeCMakeLists() {
  return `cmake_minimum_required(VERSION 3.20)
project(mom_dpcpp_cuda_input_probe NONE)
find_package(CUDAToolkit 10.1 REQUIRED)
if(NOT TARGET CUDA::cudart)
  message(FATAL_ERROR "FindCUDAToolkit did not create CUDA::cudart")
endif()
get_target_property(_mom_cudart CUDA::cudart IMPORTED_LOCATION)
if(NOT _mom_cudart)
  get_target_property(_mom_cudart CUDA::cudart IMPORTED_IMPLIB)
endif()
if(NOT _mom_cudart OR NOT EXISTS "\${_mom_cudart}")
  message(FATAL_ERROR "CUDA::cudart has no usable selected link input")
endif()
file(REAL_PATH "\${CUDA_CUDART}" _mom_cudart_found)
file(REAL_PATH "\${_mom_cudart}" _mom_cudart_imported)
file(REAL_PATH "\${CUDAToolkit_ROOT}/lib64/libcudart.so" _mom_cudart_selected)
if(NOT _mom_cudart_found STREQUAL _mom_cudart_selected OR NOT _mom_cudart_imported STREQUAL _mom_cudart_selected)
  message(FATAL_ERROR "CMake selected a CUDART outside the run-scoped SDK")
endif()
if(NOT EXISTS "\${CUDAToolkit_ROOT}/include/cuda.h" OR NOT EXISTS "\${CUDAToolkit_ROOT}/include/nvml.h" OR NOT EXISTS "\${CUDAToolkit_ROOT}/include/cuda_runtime.h")
  message(FATAL_ERROR "CMake CUDA root is missing required CUDA/NVML headers")
endif()
file(WRITE "\${CMAKE_BINARY_DIR}/mom-cuda-toolkit-result.txt" "\${CUDAToolkit_VERSION}\\n\${CUDA_CUDART}\\n\${_mom_cudart}\\n\${CUDAToolkit_INCLUDE_DIRS}\\n")
message(STATUS "DPCPP_CUDA_TOOLKIT_PROBE=PASS\\n\${CUDAToolkit_VERSION}\\n\${CUDA_CUDART}\\n\${_mom_cudart}\\n\${CUDAToolkit_INCLUDE_DIRS}")
`;
}

/** @param {DpcppCudaInputState} state @param {string} cmake @param {string} build */
const toolkitCommand = (state, cmake, build) => [ cmake, "-S", state.cudaCmakeSource, "-B", build, "-DCUDAToolkit_ROOT=" + state.cudaRoot ];

/** Run CMake's real FindCUDAToolkit in configure-only mode and retain bounded command/result evidence.
 * @param {DpcppCudaInputState} state @param {{env:NodeJS.ProcessEnv}} paths */
function probeCudaToolkit(state, paths) {
  const cmake = canonicalExecutable("/usr/bin/cmake"), command = toolkitCommand(state, cmake, state.cudaCmakeBuild),
    script = cudaToolkitProbeCMakeLists();
  if (existingEntry(state.cudaCmakeBuild) || fs.existsSync(state.cudaCmakeLists) ||
      !path.isAbsolute(state.cudaCmakeSource)) { throw new Error("CUDA toolkit smoke output already exists or is not canonical"); }
  fs.mkdirSync(state.cudaCmakeSource, { mode: 0o700 });
  fs.writeFileSync(state.cudaCmakeLists, script, { flag: "wx", mode: 0o600 });
  try {
    const result = spawnSync(cmake, command.slice(1), { cwd: repo, env: paths.env, encoding: "utf8", timeout: 60_000, maxBuffer: 8 << 20 }),
      output = (result.stdout || "") + (result.stderr || ""), resultFile = path.join(state.cudaCmakeBuild, "mom-cuda-toolkit-result.txt");
    if (!commandSucceeded(result)) {
      fs.writeFileSync(state.cudaCmakeEvidence, JSON.stringify({ version: 1, command, status: result.status, signal: result.signal,
        error: result.error?.message || null, stdout: result.stdout || "", stderr: result.stderr || "" }, null, 2) + "\n", { flag: "wx", mode: 0o600 });
      console.error(output.slice(-8192));
      throw new Error("Pruned CUDA inputs failed the actual CMake FindCUDAToolkit smoke", { cause: result.error });
    }
    const fields = fs.readFileSync(resultFile, "utf8").replace(/\r/g, "").trimEnd().split("\n");
    if (fields.length !== 4 || !/^12\.9\./.test(fields[0] || "") || fields[1] !== path.join(state.cudaRoot, "lib64/libcudart.so") ||
        fields[2] !== fields[1] || !(fields[3] || "").split(";").includes(path.join(state.cudaRoot, "include")) ||
        !output.includes("DPCPP_CUDA_TOOLKIT_PROBE=PASS")) { throw new Error("CMake CUDA toolkit probe selected incomplete or ambient inputs"); }
    const evidence = { version: 1, command, status: 0, tool: { path: cmake, sha256: fileHash(cmake) },
      script: { path: state.cudaCmakeLists, sha256: fileHash(state.cudaCmakeLists) },
      result: { toolkitVersion: fields[0], cudart: fields[1], importedCudart: fields[2],
        includeDirectories: fields[3] }, stdout: result.stdout || "", stderr: result.stderr || "" };
    writeJsonExclusive(state.cudaCmakeEvidence, evidence, 0o600);
    return evidence;
  } finally { fs.rmSync(state.cudaCmakeBuild, { recursive: true, force: true }); }
}

/** @param {string} root @param {string} relative @param {boolean} [executable] */
function inputFileRecord(root, relative, executable = false) {
  if (!safeRelative(relative)) { throw new Error("Invalid selected SDK input path"); }
  if (!fs.lstatSync(root).isDirectory() || fs.realpathSync(root) !== root) { throw new Error("Selected SDK root must be a real canonical directory: " + root); }
  const file = path.join(root, ...relative.split("/")), real = fs.realpathSync(file), rel = path.relative(fs.realpathSync(root), real), stat = fs.statSync(file);
  if (path.isAbsolute(rel) || rel === ".." || rel.startsWith(".." + path.sep) || !stat.isFile() ||
      (executable && (stat.mode & 0o111) === 0)) { throw new Error("Selected SDK input is missing, unsafe, or not executable: " + relative); }
  return { path: file, sha256: fileHash(file) };
}

/** Bind workspace source receipts without inventing a source-tar identity.
 * @param {Pick<DpcppCudaInputState["linux"], "fetchReceipt"|"preparedReceipt"|"compilerPreparedReceipt">} state
 * @param {string} workspaceRoot @returns {PreparedDpcppCudaSourceOrigin} */
function preparedDpcppCudaSourceOrigin(state, workspaceRoot) {
  ensure(typeof workspaceRoot === "string" && path.isAbsolute(workspaceRoot) && path.resolve(workspaceRoot) === workspaceRoot,
    "Prepared DPC++/CUDA source origin needs a canonical marked workspace root");
  const rootStat = existingEntry(workspaceRoot), marker = path.join(workspaceRoot, ".mom-native-sdk-workspace.json"),
    markerStat = existingEntry(marker);
  ensure(rootStat && isPlainDirectory(rootStat) && fs.realpathSync(workspaceRoot) === workspaceRoot && markerStat && isPlainFile(markerStat) &&
    fs.realpathSync(marker) === marker && fs.readFileSync(marker, "utf8") === JSON.stringify({ version: 1, checkout: repo }) + "\n",
  "Prepared DPC++/CUDA source origin needs a canonical marked workspace root");
  /** @param {string} file @param {string} label */ const receipt = (file, label) => {
    const stat = existingEntry(file), relative = path.relative(workspaceRoot, file);
    ensure(path.isAbsolute(file) && path.resolve(file) === file && Buffer.byteLength(file) <= 4096 && !/[\r\n\0]/.test(file) &&
      !path.isAbsolute(relative) && relative !== ".." && !relative.startsWith(".." + path.sep) && stat && isPlainFile(stat) && stat.nlink === 1 && stat.size <= (128 << 20) && fs.realpathSync(file) === file,
    "Prepared DPC++/CUDA source receipt is unsafe: " + label);
    return { path: file, sha256: fileHash(file) };
  };
  return { kind: "prepared-receipts", workspaceRoot, fetchReceipt: receipt(state.fetchReceipt, "fetch"),
    linuxPreparation: receipt(state.preparedReceipt, "Linux"),
    compilerPreparation: receipt(state.compilerPreparedReceipt, "compiler") };
}

function installerPins() {
  const text = fs.readFileSync(installer, "utf8");
  return { release: text.match(/^DPCPP_RELEASE=\$\{MOM_DPCPP_RELEASE-([^}]+)\}$/m)?.[1],
    dpcppSha: text.match(/^DPCPP_SHA256=\$\{MOM_DPCPP_SHA256-([0-9a-f]{64})\}$/m)?.[1],
    keyring: text.match(/^CUDA_KEYRING_SHA256=([0-9a-f]{64})$/m)?.[1],
    cudaSeries: text.match(/^CUDA_VERSION=\$\{MOM_CUDA_VERSION-([0-9]+-[0-9]+)\}$/m)?.[1] };
}

/** @param {Record<string, unknown>} packages */
const validPackages = packages => hasExactBuildFields(packages, cudaPackageNames) &&
  Object.values(packages).every(value => typeof value === "string" && /^(?:[0-9]+:)?12\.9\.[A-Za-z0-9.+~:-]{1,120}$/.test(value));

/** Offline admission requires a patch version. The producer also accepts CMake's short series.
 * @param {Record<string, unknown>} result @param {string} root @param {boolean} admission */
function toolkitResult(result, root, admission) {
  if (!hasExactBuildFields(result, [ "toolkitVersion", "cudart", "importedCudart", "includeDirectories" ])) { return false; }
  const version = result["toolkitVersion"], includes = result["includeDirectories"];
  return (admission ? /^12\.9\./.test(/** @type {string} */ (version)) :
    typeof version === "string" && (version === "12.9" || version.startsWith("12.9."))) &&
    result["cudart"] === path.join(root, "lib64/libcudart.so") && result["importedCudart"] === result["cudart"] &&
    typeof includes === "string" && includes.split(";").includes(path.join(root, "include"));
}

/** @param {{path?: unknown, sha256?: unknown}} row @param {string} file */
const matchesEvidence = (row, file) => hasExactBuildFields(row, [ "path", "sha256" ]) && row.path === file && row.sha256 === fileHash(file);

/** Capture exact source, installer, compiler, CUDA header, and minimal CMake/device-resource provenance.
 * @param {DpcppCudaInputState} state @param {DpcppCudaSourceOrigin} sourceOrigin
 * @param {Record<string,string>} packageVersions @param {{version:string,top:string,dpcppVersion:string}} cudaProbe
 * @param {ReturnType<typeof capturePackageCopyright>[]} cudaCopyrights @param {Array<{path:string,target:string}>} excluded */
function dpcppCudaInputsManifest(state, sourceOrigin, packageVersions, cudaProbe, cudaCopyrights, excluded) {
  const { release, dpcppSha, keyring, cudaSeries } = installerPins(), cmakeEvidence = readBuildJson(state.cudaCmakeEvidence);
  const source = typeof sourceOrigin === "string" || sourceOrigin?.kind === "source-tar" ?
    { name: state.linux.sourceName, tar: path.basename(state.linux.sourceTar || ""),
      tarSha256: typeof sourceOrigin === "string" ? sourceOrigin : sourceOrigin.sha256,
      fetchReceiptSha256: fileHash(state.linux.fetchReceipt), linuxPreparationSha256: fileHash(state.linux.preparedReceipt),
      compilerPreparationSha256: fileHash(state.linux.compilerPreparedReceipt) } :
    sourceOrigin?.kind === "prepared-receipts" ? { origin: "workspace-prepared-receipts",
      workspaceRoot: sourceOrigin.workspaceRoot, fetchReceipt: sourceOrigin.fetchReceipt,
      linuxPreparation: sourceOrigin.linuxPreparation, compilerPreparation: sourceOrigin.compilerPreparation } : null;
  ensure(release && dpcppSha === dpcppPins.sdk && keyring && cudaSeries === "12-9" &&
    source && (/^[0-9a-f]{64}$/.test(source.tarSha256 || "") || source.origin === "workspace-prepared-receipts"),
  "Pinned DPC++/CUDA installer provenance is incomplete or drifted");
  const marker = path.join(state.dpcppRoot, ".mom-toolchain-sha256");
  dpcppSdkIdentity(cudaProbe.dpcppVersion, fs.readFileSync(marker, "utf8"));
  const nvccVersion = cudaProbe.version;
  ensure(/\brelease 12\.9,/.test(nvccVersion) && cudaProbe.top === state.cudaRoot &&
    validPackages(packageVersions) && cmakeEvidence.status === 0 && toolkitResult(cmakeEvidence.result, state.cudaRoot, false),
  "CUDA compiler query does not identify the run-scoped CUDA 12.9 root");
  const headers = sdkSourceFiles(path.join(state.cudaRoot, "include")), packages = { ...packageVersions };
  auditCudaPackageCopyrights(state, packages, cudaCopyrights);
  return { version: 1, target: "linux-dpcpp23-cuda12.9-inputs", ...buildScopes.uncompiled,
    scope, source,
    producer: { installer: { path: installer, sha256: fileHash(installer), dpcppRelease: release, dpcppArchiveSha256: dpcppSha,
      cudaSeries: cudaSeries.replace("-", "."), cudaKeyringSha256: keyring }, helperSha256: scriptIdentity(__filename),
    consumerSha256: scriptIdentity(consumer) },
    dpcpp: { root: state.dpcppRoot, archiveSha256: dpcppPins.sdk, marker: inputFileRecord(state.dpcppRoot, ".mom-toolchain-sha256"),
      clang: inputFileRecord(state.dpcppRoot, "bin/clang", true), clangxx: inputFileRecord(state.dpcppRoot, "bin/clang++", true),
      sycl: inputFileRecord(state.dpcppRoot, "lib/libsycl.so.9"), clangVersion: cudaProbe.dpcppVersion.trim() },
    cuda: { root: state.cudaRoot, series: "12.9", packages, nvcc: inputFileRecord(state.cudaRoot, "bin/nvcc", true),
      profile: inputFileRecord(state.cudaRoot, "bin/nvcc.profile"),
      ptxas: inputFileRecord(state.cudaRoot, "bin/ptxas", true), fatbinary: inputFileRecord(state.cudaRoot, "bin/fatbinary", true),
      nvccVersion, cmakeRoot: cudaProbe.top,
      versionEvidence: { path: state.cudaVersionEvidence, sha256: fileHash(state.cudaVersionEvidence) },
      cmakeProbeEvidence: { path: state.cudaProbeEvidence, sha256: fileHash(state.cudaProbeEvidence) },
      cmakeLists: { path: state.cudaCmakeLists, sha256: fileHash(state.cudaCmakeLists) },
      cmakeEvidence: { path: state.cudaCmakeEvidence, sha256: fileHash(state.cudaCmakeEvidence) },
      headers: { files: headers, sha256: jsonHash(JSON.stringify(headers)) }, licenses: cudaCopyrights,
      libdevice: inputFileRecord(state.cudaRoot, "nvvm/libdevice/libdevice.10.bc"), cudart: inputFileRecord(state.cudaRoot, "lib64/libcudart.so"),
      staticRuntime: { cudart: inputFileRecord(state.cudaRoot, "lib64/libcudart_static.a"),
        culibos: inputFileRecord(state.cudaRoot, "lib64/libculibos.a") }, excluded }};
}

function validDpcppCudaSourceOrigin(/** @type {DpcppCudaInputState} */ state, /** @type {any} */ source) {
  const tarKeys = [ "name", "tar", "tarSha256", "fetchReceiptSha256", "linuxPreparationSha256", "compilerPreparationSha256" ];
  if (hasExactBuildFields(source, tarKeys)) {
    return typeof state.linux.sourceTar === "string" && source.name === state.linux.sourceName && source.tar === path.basename(state.linux.sourceTar) &&
      [ source.tarSha256, source.fetchReceiptSha256, source.linuxPreparationSha256, source.compilerPreparationSha256 ].every(value => /^[0-9a-f]{64}$/.test(value || "")) &&
      source.fetchReceiptSha256 === fileHash(state.linux.fetchReceipt) && source.linuxPreparationSha256 === fileHash(state.linux.preparedReceipt) &&
      source.compilerPreparationSha256 === fileHash(state.linux.compilerPreparedReceipt);
  }
  if (!hasExactBuildFields(source, [ "origin", "workspaceRoot", "fetchReceipt", "linuxPreparation", "compilerPreparation" ]) ||
      source.origin !== "workspace-prepared-receipts" || state.workspaceRoot !== source.workspaceRoot) { return false; }
  try {
    // Use the producer's path/marker checks again; a second implementation would drift.
    const { kind, ...expected } = preparedDpcppCudaSourceOrigin(state.linux, source.workspaceRoot);
    return kind === "prepared-receipts" && isDeepStrictEqual(source, { origin: "workspace-prepared-receipts", ...expected });
  } catch { return false; }
}

/** Re-admit the small handoff without treating it as a completed DPC++ runtime SDK.
 * Historical installer/helper digests require an external same-run artifact and manifest pin.
 * @param {DpcppCudaInputState} state @param {any} record @param {string} [expectedManifestSha256] */
function auditDpcppCudaInputs(state, record, expectedManifestSha256) {
  for (const directory of [ state.root, state.dpcppRoot, state.cudaRoot, path.join(state.cudaRoot, "include") ]) {
    ensure(fs.lstatSync(directory).isDirectory() && fs.realpathSync(directory) === directory,
      "DPC++/CUDA handoff roots must be real canonical directories: " + directory);
  }
  const externallyPinned = expectedManifestSha256 !== undefined;
  if (externallyPinned) {
    const manifestStat = existingEntry(state.manifest);
    ensure(/^[a-f0-9]{64}$/.test(expectedManifestSha256) && manifestStat && isPlainFile(manifestStat) && fs.realpathSync(state.manifest) === state.manifest,
      "DPC++/CUDA manifest differs from its external same-run pin");
    const { value: sealedRecord } = readBuildJsonSnapshot(state.manifest, undefined,
      { sha256: expectedManifestSha256, message: "DPC++/CUDA manifest differs from its external same-run pin" });
    ensure(isDeepStrictEqual(record, sealedRecord) && fileHash(state.manifest) === expectedManifestSha256,
      "DPC++/CUDA record does not match its externally pinned manifest");
  }
  const { release, keyring } = installerPins();
  if (!hasExactBuildFields(record, [ "version", "target", "buildOnly", "compiled", "executed", "publicationQualified", "scope", "source", "producer", "dpcpp", "cuda" ]) ||
      record.version !== 1 || record.target !== "linux-dpcpp23-cuda12.9-inputs" ||
      !hasBuildScope(record, buildScopes.uncompiled) ||
      record.scope !== scope || !validDpcppCudaSourceOrigin(state, record.source) ||
      !hasExactBuildFields(record.producer, [ "installer", "helperSha256", "consumerSha256" ]) ||
      !/^[a-f0-9]{64}$/.test(record.producer.helperSha256 || "") ||
      !externallyPinned && record.producer.helperSha256 !== scriptIdentity(__filename) ||
      !/^[a-f0-9]{64}$/.test(record.producer.consumerSha256 || "") || record.producer.consumerSha256 !== scriptIdentity(consumer) ||
      !hasExactBuildFields(record.producer.installer, [ "path", "sha256", "dpcppRelease", "dpcppArchiveSha256", "cudaSeries", "cudaKeyringSha256" ]) ||
      record.producer.installer.path !== installer || !/^[a-f0-9]{64}$/.test(record.producer.installer.sha256 || "") ||
      !externallyPinned && record.producer.installer.sha256 !== fileHash(installer) ||
      record.producer.installer.dpcppRelease !== release || record.producer.installer.dpcppArchiveSha256 !== dpcppPins.sdk ||
      record.producer.installer.cudaSeries !== "12.9" || record.producer.installer.cudaKeyringSha256 !== keyring ||
      !hasExactBuildFields(record.dpcpp, [ "root", "archiveSha256", "marker", "clang", "clangxx", "sycl", "clangVersion" ]) ||
      record.dpcpp.root !== state.dpcppRoot || record.dpcpp.archiveSha256 !== dpcppPins.sdk ||
      !hasExactBuildFields(record.cuda, [ "root", "series", "packages", "nvcc", "profile", "ptxas", "fatbinary", "nvccVersion", "cmakeRoot", "versionEvidence", "cmakeProbeEvidence",
        "cmakeLists", "cmakeEvidence", "headers", "licenses", "libdevice", "cudart", "staticRuntime", "excluded" ]) ||
      record.cuda.root !== state.cudaRoot || record.cuda.series !== "12.9" || record.cuda.cmakeRoot !== state.cudaRoot ||
      !hasExactBuildFields(record.cuda.staticRuntime, [ "cudart", "culibos" ]) ||
      !/\brelease 12\.9,/.test(record.cuda.nvccVersion || "") ||
      !matchesEvidence(record.cuda.versionEvidence, state.cudaVersionEvidence) ||
      fs.readFileSync(state.cudaVersionEvidence, "utf8") !== record.cuda.nvccVersion ||
      !matchesEvidence(record.cuda.cmakeProbeEvidence, state.cudaProbeEvidence) ||
      !matchesEvidence(record.cuda.cmakeLists, state.cudaCmakeLists) || !matchesEvidence(record.cuda.cmakeEvidence, state.cudaCmakeEvidence) ||
      !validPackages(record.cuda.packages) ||
      !Array.isArray(record.cuda.excluded) || record.cuda.excluded.some((/** @type {{path?:unknown,target?:unknown}} */ item) => !hasExactBuildFields(item, [ "path", "target" ]) ||
        item.path !== "include/nvrtc.h" || item.target !== "/opt/mom/nvrtc-13.3.33/include/nvrtc.h")) {
    throw new Error("DPC++/CUDA input handoff provenance is malformed or stale");
  }
  auditCudaPackageCopyrights(state, record.cuda.packages, record.cuda.licenses);
  const marker = fs.readFileSync(path.join(state.dpcppRoot, ".mom-toolchain-sha256"), "utf8");
  dpcppSdkIdentity(record.dpcpp.clangVersion, marker);
  // Probe scratch may move with RUNNER_TEMP; unlike the SDK root, a pinned producer path
  // need only stay canonical, bounded and tied to this run. Unpinned admission stays local.
  const cmakeEvidence = readBuildJson(state.cudaCmakeEvidence), cmake = cmakeEvidence?.tool?.path,
    cmakeBuild = externallyPinned ? cmakeEvidence?.command?.[4] : state.cudaCmakeBuild,
    validCmakeBuild = typeof cmakeBuild === "string" && path.isAbsolute(cmakeBuild) && Buffer.byteLength(cmakeBuild) <= 4096 &&
      !/[\r\n\0]/.test(cmakeBuild) && path.normalize(cmakeBuild) === cmakeBuild &&
      path.basename(cmakeBuild) === path.basename(state.cudaCmakeBuild),
    expectedCmakeCommand = toolkitCommand(state, cmake, cmakeBuild);
  ensure(hasExactBuildFields(cmakeEvidence, [ "version", "command", "status", "tool", "script", "result", "stdout", "stderr" ]) && cmakeEvidence.version === 1 &&
    cmakeEvidence.status === 0 && validCmakeBuild && isDeepStrictEqual(cmakeEvidence.command, expectedCmakeCommand) &&
    hasExactBuildFields(cmakeEvidence.tool, [ "path", "sha256" ]) && typeof cmake === "string" && path.isAbsolute(cmake) &&
    !/[\r\n\0]/.test(cmake) && isSha256(cmakeEvidence.tool.sha256) &&
    matchesEvidence(cmakeEvidence.script, state.cudaCmakeLists) && toolkitResult(cmakeEvidence.result, state.cudaRoot, true) &&
    typeof cmakeEvidence.stdout === "string" && cmakeEvidence.stdout.includes("DPCPP_CUDA_TOOLKIT_PROBE=PASS") && typeof cmakeEvidence.stderr === "string",
  "CUDA handoff is missing the successful same-root CMake toolkit smoke");
  for (const [ root, row, relative, executable ] of [[ state.dpcppRoot, record.dpcpp.marker, ".mom-toolchain-sha256", false ],
    [ state.dpcppRoot, record.dpcpp.clang, "bin/clang", true ], [ state.dpcppRoot, record.dpcpp.clangxx, "bin/clang++", true ],
    [ state.dpcppRoot, record.dpcpp.sycl, "lib/libsycl.so.9", false ],
    [ state.cudaRoot, record.cuda.nvcc, "bin/nvcc", true ], [ state.cudaRoot, record.cuda.profile, "bin/nvcc.profile", false ],
    [ state.cudaRoot, record.cuda.ptxas, "bin/ptxas", true ], [ state.cudaRoot, record.cuda.fatbinary, "bin/fatbinary", true ],
    [ state.cudaRoot, record.cuda.libdevice, "nvvm/libdevice/libdevice.10.bc", false ], [ state.cudaRoot, record.cuda.cudart, "lib64/libcudart.so", false ],
    [ state.cudaRoot, record.cuda.staticRuntime?.cudart, "lib64/libcudart_static.a", false ],
    [ state.cudaRoot, record.cuda.staticRuntime?.culibos, "lib64/libculibos.a", false ]]) {
    if (!hasExactBuildFields(row, [ "path", "sha256" ]) || row.path !== path.join(root, relative) || !/^[0-9a-f]{64}$/.test(row.sha256 || "") ||
        inputFileRecord(root, relative, executable).sha256 !== row.sha256) { throw new Error("Selected DPC++/CUDA input changed: " + relative); }
  }
  ensure(isStaticArchive(record.cuda.staticRuntime.cudart.path) && isStaticArchive(record.cuda.staticRuntime.culibos.path),
    "CUDA static-runtime inputs are not regular static archives");
  const headers = sdkSourceFiles(path.join(state.cudaRoot, "include"));
  const probeText = fs.readFileSync(state.cudaProbeEvidence, "utf8"), probeTop = probeText.match(/^#\$ TOP=(.+)$/m)?.[1]?.trim();
  if (!hasExactBuildFields(record.cuda.headers, [ "files", "sha256" ]) || !isDeepStrictEqual(headers, record.cuda.headers.files) ||
      record.cuda.headers.sha256 !== jsonHash(JSON.stringify(headers)) ||
      ![ "cuda.h", "nvml.h", "cuda_runtime.h" ].every(name => Object.hasOwn(headers, name)) || !probeTop || path.resolve(probeTop) !== state.cudaRoot ||
      record.cuda.excluded.length > 1) { throw new Error("CUDA headers are incomplete or changed after handoff"); }
  return record;
}

/** NVCC deliberately rejects CMake's sentinel argument after printing toolkit metadata.
 * Accept that exact diagnostic, not arbitrary failed queries or an ambient toolkit root.
 * @param {Pick<import("node:child_process").SpawnSyncReturns<string>,"status"|"signal"|"error"|"stdout"|"stderr">} version
 * @param {Pick<import("node:child_process").SpawnSyncReturns<string>,"status"|"signal"|"error"|"stdout"|"stderr">} probe
 * @param {string} root */
function cudaToolkitProbeRoot(version, probe, root) {
  const top = ((probe.stdout || "") + (probe.stderr || "")).match(/^#\$ TOP=(.+)$/m)?.[1]?.trim(),
    sentinel = probe.status === 1 && /^nvcc fatal\s*: Don't know what to do with '__cmake_determine_cuda'\s*$/m.test(probe.stderr || "");
  if (!commandSucceeded(version) || probe.error || probe.signal ||
      probe.status !== 0 && !sentinel || !top || path.resolve(top) !== root) {
    throw new Error("Captured CUDA root does not satisfy the public CMake toolkit probe", { cause: probe.error || version.error });
  }
  return root;
}

/** Copy and prove the pinned installed DPC++/CUDA inputs into one fresh stable state root.
 * `sourceOrigin` is the existing CI tar digest or a local prepared-receipt origin; both
 * routes share the exact same vendor copies, probes, manifest payload checks and auditor.
 * @param {DpcppCudaInputState} state @param {{dpcpp:string,cuda:string}} installedRoots
 * @param {DpcppCudaSourceOrigin} sourceOrigin @param {NodeJS.ProcessEnv} environment */
function stageDpcppCudaInputs(state, installedRoots, sourceOrigin, environment) {
  ensure(hasExactBuildFields(installedRoots, [ "cuda", "dpcpp" ]) &&
    ![ state.root, state.dpcppRoot, state.cudaRoot ].some(file => existingEntry(file)) &&
    fs.realpathSync(path.dirname(state.root)) === path.dirname(state.root),
  "DPC++/CUDA staging needs a fresh output beneath a canonical parent");
  for (const [ name, root ] of Object.entries(installedRoots)) {
    const stat = typeof root === "string" ? existingEntry(root) : undefined;
    if (typeof root !== "string" || !path.isAbsolute(root) || path.resolve(root) !== root || !stat || !isPlainDirectory(stat) || fs.realpathSync(root) !== root) { throw new Error("Installed DPC++/CUDA root is not a canonical directory: " + name); }
  }
  fs.mkdirSync(state.root, { mode: 0o700 });
  copyDpcppBuildInputs(installedRoots.dpcpp, state.dpcppRoot);
  const excluded = copyCudaBuildInputs(installedRoots.cuda, state.cudaRoot), packages = spawnSync("/usr/bin/dpkg-query",
    // These are dpkg's fields, not JavaScript template expressions.
    // eslint-disable-next-line no-template-curly-in-string
    [ "-W", "-f=${Package}\t${Version}\n", ...cudaPackageNames ],
    { encoding: "utf8", env: environment, timeout: 30000, maxBuffer: 1 << 20 });
  checkCommand(packages, "CUDA package provenance query failed");
  const packageVersions = Object.fromEntries(packages.stdout.trim().split(/\r?\n/).map(line => line.split("\t"))),
    cudaCopyrights = cudaPackageNames.map(name => capturePackageCopyright(state, name, packageVersions[name])),
    clangVersion = spawnSync(path.join(state.dpcppRoot, "bin/clang++"), [ "--version" ], { encoding: "utf8", env: environment,
      timeout: 30000, maxBuffer: 1 << 20 });
  if (!commandSucceeded(clangVersion) || !clangVersion.stdout) {
    throw new Error("Pinned DPC++ compiler identity query failed", { cause: clangVersion.error });
  }
  const nvcc = path.join(state.cudaRoot, "bin/nvcc"), version = spawnSync(nvcc, [ "--version" ], { encoding: "utf8", env: environment,
      timeout: 30000, maxBuffer: 1 << 20 }),
    probe = spawnSync(nvcc, [ "-v", "__cmake_determine_cuda" ], { encoding: "utf8", env: environment, timeout: 30000, maxBuffer: 8 << 20 }),
    probeText = (probe.stdout || "") + (probe.stderr || "");
  fs.writeFileSync(state.cudaVersionEvidence, version.stdout || "", { flag: "wx", mode: 0o600 });
  fs.writeFileSync(state.cudaProbeEvidence, probeText, { flag: "wx", mode: 0o600 });
  const top = cudaToolkitProbeRoot(version, probe, state.cudaRoot);
  probeCudaToolkit(state, { env: environment });
  const record = dpcppCudaInputsManifest(state, sourceOrigin, packageVersions,
    { version: version.stdout, top, dpcppVersion: clangVersion.stdout }, cudaCopyrights, excluded);
  writeJsonExclusive(state.manifest, record, 0o600);
  auditDpcppCudaInputs(state, readBuildJson(state.manifest));
  return record;
}

const imageInclude = "cuda-images.inc", imageResult = "result.json", imageFiles = [ imageInclude, imageInclude + ".json", imageResult ];

const cutlass = require("./pins").selectPin("archives", "cutlass");
const cutlassInstaller = path.join(repo, "scripts/install-cutlass.sh"), cutlassRelease = cutlass.version.slice(1);

// Record terms from the runtime, static-development and NVML-header payloads.
// cuda-minimal-build is only a dependency metapackage and ships no copyright file.
/** @param {string} name */
const cudaCopyrightName = name => name.replace(/-12-9$/, "-12.9-copyright.txt");

/** @param {string} root @param {string} handoffRoot */
function cudaImageOutputs(root, handoffRoot) {
  const headerRoot = path.join(root, "headers"), cutlassRoot = path.join(root, "cutlass"),
    output = path.join(root, "bundle"), noticeRoot = path.join(handoffRoot, "notice-sources");
  return { root, headerRoot, output, cutlassRoot, cutlassInclude: path.join(cutlassRoot, "include"),
    cutlassMarker: path.join(cutlassRoot, ".mom-version"), cutlassLicense: path.join(cutlassRoot, "LICENSE.txt"),
    header126: path.join(headerRoot, "cuda-12.6.inc"), header133: path.join(headerRoot, "cuda-13.3.inc"),
    config: path.join(root, "worker-config.json"), result: path.join(output, imageResult),
    handoffRoot, noticeRoot, noticeManifest: path.join(noticeRoot, "manifest.json") };
}

/** Same-run build-only CUDA image inputs and the admitted image/license-source handoff.
 * @param {Pick<ReturnType<typeof import("./native-ci-linux-sources").ciPaths>, "suffix" | "runnerTemp">} paths @param {NodeJS.ProcessEnv} [environment] */
function cudaImagesStatePaths(paths, environment = process.env) {
  const { suffix, runnerTemp } = paths, linuxError = "Native NVRTC linux roots must exactly match this workflow run",
    imageError = "Native CUDA image inputs must exactly match this run's source, SDK and output roots";
  const linux = {
    source: ciLinuxSources.jobRoot("NVRTC_LINUX_SOURCE", suffix, environment, linuxError).root,
    sdkRoot: ciLinuxSources.jobRoot("NVRTC_LINUX_SDK", suffix, environment, linuxError).root,
  };
  const dpcpp = ciLinuxSources.dpcppCudaInputsStatePaths(paths, environment),
    { name: source126Name, root: source126 } = ciLinuxSources.jobRoot("NVRTC_LINUX_126_SOURCE", suffix, environment, imageError),
    { name: sdk126Name, root: sdk126 } = ciLinuxSources.jobRoot("NVRTC_LINUX_126_SDK", suffix, environment, imageError),
    { name, root } = ciLinuxSources.jobRoot("CUDA_IMAGES", suffix, environment, imageError, runnerTemp),
    handoffName = `mom-native-cuda-images-handoff-${suffix}`, handoffRoot = path.join(temp, handoffName),
    tar = path.join(runnerTemp, `native-linux-cuda-images-${suffix}.tar`);
  return { linux, source126, source126Name, sdk126, sdk126Name, dpcpp, name, handoffName, tar,
    ...cudaImageOutputs(root, handoffRoot),
    incomingDpcppTar: path.join(runnerTemp, "incoming", path.basename(dpcpp.sdkTar)) };
}

/** Bind a worker to the exact NVRTC cohort, same-run CUDA 12.9 header root, licenses and compiler.
 * The public image builder then compiles actual kernels with that NVRTC/header pairing.
 * @param {ReturnType<typeof nvrtcSdkInputs>} admitted @param {{cohort: "linux" | "linux-12.6", headerPack: string,
 * cudaInclude: string, cutlassInclude: string, cutlassMarker: string, cutlassLicense: string,
 * cudaCopyrightLicenses: string[], cudaCopyrightManifest: string, compiler: string,
 * compilerIdentity: string, installer: string}} input */
function cudaImageWorkerRecipe(admitted, input) {
  const receipt = admitted.receipt, pins = nvrtcCohortInfo("linux", input.cohort), sdkRoot = receipt.output,
    sdkInclude = path.join(sdkRoot, "include"), sdkLib = path.join(sdkRoot, "lib64");
  ensure(receipt.platform === "linux" && receipt.cohort === input.cohort && receipt.vendorVersion === pins.version &&
    receipt.vendorPrebuilt === true && receipt.sourceRebuilt === false && receipt.compiled === false &&
    receipt.publicationQualified === false && receipt.redistributionQualified === false &&
    admitted.files && /^[a-f0-9]{64}$/.test(admitted.receiptSha256 || "") &&
    admitted.files[admitted.receiptFile] === admitted.receiptSha256,
  "CUDA image worker needs the exact admitted Linux NVRTC cohort and build-only receipt");
  const licenses = [ path.join(sdkRoot, "licenses/nvrtc/LICENSE"),
    ...(input.cohort === "linux" ? [ path.join(sdkRoot, "licenses/nvptxcompiler/LICENSE") ] : []) ];
  if (licenses.some(file => !admitted.files[file])) { throw new Error("CUDA image worker inputs must retain every admitted NVRTC license hash"); }
  for (const [ file, hash ] of Object.entries(admitted.files)) {
    if (!/^[a-f0-9]{64}$/.test(hash) || fileHash(file) !== hash) { throw new Error("CUDA image SDK closure changed before worker configuration: " + file); }
  }
  const header = cudaHeaderInputs(input.headerPack), headerRoots = header.manifest["roots"],
    cudaInclude = fs.realpathSync(input.cudaInclude), cutlassInclude = fs.realpathSync(input.cutlassInclude),
    expectedRoots = new Set([ cudaInclude, cutlassInclude ]), nestedCccl = path.join(cudaInclude, "cccl");
  if (fs.existsSync(path.join(nestedCccl, "cuda/std/cstdint"))) { expectedRoots.add(fs.realpathSync(nestedCccl)); }
  ensure(Array.isArray(headerRoots) && headerRoots.length === expectedRoots.size &&
    !headerRoots.some(root => typeof root !== "string" || !expectedRoots.has(root)) && !headerRoots.includes(fs.realpathSync(sdkInclude)),
  "CUDA image header pack must bind only the same-run CUDA 12.9 and pinned CUTLASS roots, not NVRTC-only headers");
  const extraInputs = [ input.compiler, input.compilerIdentity, input.cutlassMarker, input.cutlassLicense,
    ...input.cudaCopyrightLicenses, input.cudaCopyrightManifest, input.installer ];
  /** @type {Record<string, string>} */ const inputs = { ...admitted.files };
  for (const file of extraInputs) { inputs[fs.realpathSync(file)] = fileHash(file); }
  return { headerPack: input.headerPack, worker: { command: fs.realpathSync(input.compiler),
    args: [ "-std=c++20", "-O2", "-I" + sdkInclude, "{source}", "-L" + sdkLib,
      "-Wl,-rpath," + sdkLib, "-lnvrtc", "-pthread", "-o", "{output}" ],
    inputs, environment: { LD_LIBRARY_PATH: sdkLib }}};
}

/** @typedef {{path:string,sha256:string}} CudaNoticeSourceReference */
/** @typedef {ReturnType<typeof cutlassSourceArchive>} CudaNoticeArchiveSource */
/** @typedef {{component:string,version:string,sourcePath:string,file:string,sha256:string,bytes:number,
 * sourceReceipt:CudaNoticeSourceReference}} CudaNoticeSource */
/** @typedef {{format:"mom-cuda-notice-sources-v1",scope:"CUDA/NVRTC/CUTLASS source license bodies only",
 * completeNativeNotices:false,sourceArchive:CudaNoticeArchiveSource,sources:CudaNoticeSource[]}} CudaNoticeSourcePlan */

/** @param {string} installerSha256 @param {string} marker @param {string} markerSha256 */
function cutlassSourceArchive(installerSha256, marker, markerSha256) {
  return { version: cutlassRelease, url: cutlass.url, sha256: cutlass.sha256, member: `cutlass-${cutlassRelease}/LICENSE.txt`,
    installer: { path: cutlassInstaller, sha256: installerSha256 }, archiveMarker: { path: marker, sha256: markerSha256 }};
}

/** @typedef {{package:string,path:string,sha256:string,version:string}} CudaLicense */
/** @typedef {{sdk126:string,linux:{sdkRoot:string},dpcpp:{manifest:string},cutlassMarker:string,cutlassLicense:string}} NoticePaths */

/** The same ordered license list drives capture and admission. Each side supplies its own evidence
 * for the SDKs and shared inputs. Compiler associations are never serialized.
 * @template {{version:string,receipt:CudaNoticeSourceReference,license:(file:string)=>string}} T
 * @param {NoticePaths} state @param {CudaLicense[]} licenses @param {T} baseline @param {T} modern
 * @param {(file:string)=>string} hash */
function cudaNoticeSpecs(state, licenses, baseline, modern, hash) {
  const both = [ baseline, modern ];
  /** @param {T} sdk @param {string} root @param {string} component @param {string} file */
  function nvrtc(sdk, root, component, file) {
    const sourcePath = path.join(root, "licenses", component, "LICENSE");
    return { component, version: sdk.version, sourcePath, file, sha256: sdk.license(sourcePath),
      sourceReceipt: sdk.receipt, compilers: [ sdk ]};
  }
  return [
    ...licenses.map(row => ({ component: row.package.replace(/-12-9$/, ""), version: row.version, sourcePath: row.path,
      file: cudaCopyrightName(row.package), sha256: row.sha256, compilers: both,
      sourceReceipt: { path: state.dpcpp.manifest, sha256: hash(state.dpcpp.manifest) }})),
    nvrtc(baseline, state.sdk126, "nvrtc", "nvrtc-12.6-LICENSE.txt"),
    nvrtc(modern, state.linux.sdkRoot, "nvrtc", "nvrtc-13.3-LICENSE.txt"),
    nvrtc(modern, state.linux.sdkRoot, "nvptxcompiler", "nvptxcompiler-13.3-LICENSE.txt"),
    { component: "cutlass", version: cutlassRelease, sourcePath: state.cutlassLicense,
      file: "cutlass-4.6.1-LICENSE.txt", sha256: cutlass.licenseSha256, compilers: both,
      sourceReceipt: { path: state.cutlassMarker, sha256: hash(state.cutlassMarker) }},
  ];
}

/** Bind exact CUDA/NVRTC/CUTLASS license bodies to the receipts that supplied them.
 * This subset is explicitly not a complete native-distribution notice set.
 * @param {NoticePaths & {dpcpp:{root:string}}} state
 * @param {{cuda:{licenses:CudaLicense[],packages:Record<string,string>}}} dpcpp
 * @param {ReturnType<typeof nvrtcSdkInputs>} baseline @param {ReturnType<typeof nvrtcSdkInputs>} modern
 * @returns {CudaNoticeSourcePlan} */
function cudaNoticeSourcePlan(state, dpcpp, baseline, modern) {
  const installerText = fs.readFileSync(cutlassInstaller, "utf8");
  ensure(installerText.includes(`MOM_CUTLASS_VERSION=${cutlass.version}`) &&
    installerText.includes(`MOM_CUTLASS_SHA256=${cutlass.sha256}`) &&
    installerText.includes(`MOM_CUTLASS_LICENSE_SHA256=${cutlass.licenseSha256}`) &&
    /MOM_CUTLASS_URL="https:\/\/github\.com\/NVIDIA\/cutlass\/archive\/refs\/tags\/\$\{MOM_CUTLASS_VERSION\}\.tar\.gz"/.test(installerText) &&
    fs.readFileSync(state.cutlassMarker, "utf8").trim() === cutlass.sha256 &&
    fileHash(state.cutlassLicense) === cutlass.licenseSha256 && baseline.receipt.cohort === "linux-12.6" &&
    modern.receipt.cohort === "linux" && dpcpp.cuda.licenses.length === cudaPackageNames.length &&
    !dpcpp.cuda.licenses.some((row, index) => row.package !== cudaPackageNames[index] ||
      row.version !== dpcpp.cuda.packages[row.package] || row.path !== path.join(state.dpcpp.root, "licenses", row.package, "copyright")),
  "CUDA license sources do not match the pinned same-run package, NVRTC and CUTLASS inputs");
  const licenseError = "CUDA/NVRTC license body is not bound by its admitted producer receipt";
  /** @param {ReturnType<typeof nvrtcSdkInputs>} sdk */
  function liveSdk(sdk) {
    return { version: sdk.receipt.vendorVersion, receipt: { path: sdk.receiptFile, sha256: sdk.receiptSha256 },
      license(/** @type {string} */ file) {
        const sha256 = fileHash(file);
        ensure(sdk.files[file] === sha256, licenseError);
        return sha256;
      } };
  }
  ensure(!dpcpp.cuda.licenses.some(row => row.sha256 !== fileHash(row.path)), licenseError);
  const specs = cudaNoticeSpecs(state, dpcpp.cuda.licenses, liveSdk(baseline), liveSdk(modern), fileHash);
  const sources = specs.map(({ component, version, sourcePath, file, sha256, sourceReceipt }) => {
    const stat = fs.lstatSync(sourcePath);
    ensure(isPlainFile(stat) && fs.realpathSync(sourcePath) === sourcePath && stat.size >= 1 && stat.size <= (2 << 20),
      "CUDA notice source must be a bounded canonical regular file: " + file);
    return { component, version, sourcePath, file, sha256, bytes: stat.size, sourceReceipt };
  });
  return { format: "mom-cuda-notice-sources-v1", scope: "CUDA/NVRTC/CUTLASS source license bodies only", completeNativeNotices: false,
    sourceArchive: cutlassSourceArchive(fileHash(cutlassInstaller), state.cutlassMarker, fileHash(state.cutlassMarker)), sources };
}

/** @param {Pick<ReturnType<typeof cudaImagesStatePaths>, "noticeRoot" | "noticeManifest">} state @param {CudaNoticeSourcePlan} plan */
function retainCudaNoticeSources(state, plan) {
  if (existingEntry(state.noticeRoot) || existingEntry(state.noticeManifest) ||
      plan.completeNativeNotices !== false || plan.sources.length !== 7) { throw new Error("CUDA notice-source handoff requires a fresh exact source bundle"); }
  fs.mkdirSync(state.noticeRoot, { mode: 0o700 });
  let totalBytes = 0;
  for (const row of plan.sources) {
    if (!safeRelative(row.file) || row.file.includes("/") || !path.isAbsolute(row.sourcePath) || !isSha256(row.sha256) ||
        !boundedInteger(row.bytes, 1, 2 << 20) || !path.isAbsolute(row.sourceReceipt.path) ||
        !isSha256(row.sourceReceipt.sha256)) { throw new Error("CUDA notice-source row is malformed or oversized"); }
    const sourceStat = fs.lstatSync(row.sourcePath), receiptStat = fs.lstatSync(row.sourceReceipt.path);
    if (!isPlainFile(sourceStat) || fs.realpathSync(row.sourcePath) !== row.sourcePath ||
        sourceStat.size !== row.bytes || fileHash(row.sourcePath) !== row.sha256 || !isPlainFile(receiptStat) ||
        fileHash(row.sourceReceipt.path) !== row.sourceReceipt.sha256) { throw new Error("CUDA notice source or its receipt changed: " + row.file); }
    totalBytes += row.bytes;
    if (!Number.isSafeInteger(totalBytes) || totalBytes > (8 << 20)) { throw new Error("CUDA notice-source bundle exceeds its total byte bound"); }
    const destination = path.join(state.noticeRoot, row.file);
    fs.copyFileSync(row.sourcePath, destination, fs.constants.COPYFILE_EXCL); fs.chmodSync(destination, 0o644);
    if (fileHash(destination) !== row.sha256 || fs.statSync(destination).size !== row.bytes) { throw new Error("CUDA notice copy differs from its admitted source: " + row.file); }
  }
  writeJsonExclusive(state.noticeManifest, plan, 0o600);
  return auditCudaNoticeFiles(state, plan);
}

/** @param {Pick<ReturnType<typeof cudaImagesStatePaths>, "noticeRoot" | "noticeManifest">} state @param {CudaNoticeSourcePlan} [expected]
 * @returns {{manifest:CudaNoticeSourcePlan,manifestSha256:string,files:Array<{path:string,sha256:string,bytes:number}>}} */
function auditCudaNoticeFiles(state, expected) {
  const rootStat = existingEntry(state.noticeRoot), manifestStat = existingEntry(state.noticeManifest);
  ensure(rootStat && isPlainDirectory(rootStat) && fs.realpathSync(state.noticeRoot) === state.noticeRoot &&
    manifestStat && isPlainFile(manifestStat) && manifestStat.size <= (64 << 10),
  "CUDA notice-source artifact root or manifest is missing, unsafe or excessive");
  const manifest = readBuildJson(state.noticeManifest), plan = expected || manifest;
  const sources = isRecord(plan) && plan["sources"];
  if (!Array.isArray(sources) || !isDeepStrictEqual(manifest, plan)) { throw new Error("CUDA notice-source manifest changed during handoff"); }
  const names = [ "manifest.json", ...sources.map(row => row.file) ].sort();
  ensure(new Set(names).size === names.length && isDeepStrictEqual(fs.readdirSync(state.noticeRoot).sort(), names),
    "CUDA notice-source artifact has missing or unexpected files");
  const files = [];
  for (const row of sources) {
    const destination = path.join(state.noticeRoot, row.file), stat = fs.lstatSync(destination);
    if (!safeRelative(row.file) || row.file.includes("/") || !isSha256(row.sha256) ||
        !boundedInteger(row.bytes, 1, 2 << 20) || !isPlainFile(stat) ||
        (stat.mode & 0o111) !== 0 || stat.size !== row.bytes || fileHash(destination) !== row.sha256) {
      throw new Error("CUDA notice-source artifact failed exact body verification: " + row.file);
    }
    files.push({ path: destination, sha256: row.sha256, bytes: row.bytes });
  }
  return { manifest, manifestSha256: fileHash(state.noticeManifest), files };
}

/** @param {NoticePaths & {noticeRoot:string,noticeManifest:string,dpcpp:{root:string}}} state
 * @param {ReturnType<typeof auditDpcppCudaInputs>} dpcpp
 * @param {unknown} imageManifest @param {CudaNoticeSourcePlan} [expected]
 * @returns {{path:string,manifest:string,manifestSha256:string,files:Array<{path:string,sha256:string,bytes:number}>,completeNativeNotices:false}} */
function auditCudaNoticeSources(state, dpcpp, imageManifest, expected) {
  const filesAudit = auditCudaNoticeFiles(state, expected), manifest = filesAudit.manifest,
    compilers = imageManifest && typeof imageManifest === "object" && Array.isArray(Reflect.get(imageManifest, "compilers")) ?
      /** @type {Array<{major:number,minor:number,inputs:Record<string,string>}>} */ (Reflect.get(imageManifest, "compilers")) : [],
    compiler126 = compilers.find(row => row.major === 12 && row.minor === 6), compiler133 = compilers.find(row => row.major === 13 && row.minor === 3),
    installerSha256 = fileHash(cutlassInstaller),
    nvrtc126 = nvrtcCohortInfo("linux", "linux-12.6"), nvrtc133 = nvrtcCohortInfo("linux", "linux"),
    cutlassMarker = state.cutlassMarker, installerHash126 = compiler126?.inputs[cutlassInstaller], installerHash133 = compiler133?.inputs[cutlassInstaller];
  /** @param {Record<string,string> | undefined} inputs @param {string} file */
  const inputHash = (inputs, file) => {
    const value = inputs?.[file];
    if (!isSha256(value)) { throw new Error("CUDA image input receipt omits notice source: " + file); }
    return value;
  };
  ensure(compilers.length === 2 && compiler126 && compiler133 && installerHash126 === installerSha256 && installerHash133 === installerSha256 &&
    isRecord(manifest) && manifest.format === "mom-cuda-notice-sources-v1" &&
    manifest.scope === "CUDA/NVRTC/CUTLASS source license bodies only" && manifest.completeNativeNotices === false &&
    Array.isArray(manifest.sources) && manifest.sources.length === 7 &&
    hasExactBuildFields(manifest.sourceArchive, [ "version", "url", "sha256", "member", "installer", "archiveMarker" ]),
  "CUDA notice-source artifact is missing or has an invalid/incomplete manifest");
  /** @param {{inputs:Record<string,string>}} compiler @param {string} version @param {string} root */
  function recordedSdk({ inputs }, version, root) {
    const file = path.join(root, "sdk.json");
    return { inputs, version, receipt: { path: file, sha256: inputHash(inputs, file) },
      license: (/** @type {string} */ source) => inputHash(inputs, source) };
  }
  const specs = cudaNoticeSpecs(state, dpcpp.cuda.licenses,
    recordedSdk(compiler126, nvrtc126.version, state.sdk126), recordedSdk(compiler133, nvrtc133.version, state.linux.sdkRoot),
    file => inputHash(compiler126.inputs, file));
  const rawSources = manifest.sources;
  ensure(hasExactBuildFields(manifest, [ "format", "scope", "completeNativeNotices", "sourceArchive", "sources" ]) &&
    isDeepStrictEqual(manifest.sourceArchive, cutlassSourceArchive(installerSha256, cutlassMarker, inputHash(compiler126.inputs, cutlassMarker))),
  "CUDA notice-source manifest differs from the pinned CUTLASS archive or worker recipe");
  let totalBytes = 0;
  const expectedRows = specs.map((spec, index) => {
    const { compilers: requiredCompilers, ...source } = spec;
    const row = rawSources[index], bytes = row && row.bytes;
    if (!row || !boundedInteger(bytes, 1, 2 << 20)) { throw new Error("CUDA notice-source body exceeds its bound"); }
    for (const compiler of requiredCompilers) {
      if (inputHash(compiler.inputs, spec.sourcePath) !== spec.sha256 ||
          inputHash(compiler.inputs, spec.sourceReceipt.path) !== spec.sourceReceipt.sha256) {
        throw new Error("CUDA image worker recipe no longer binds notice source and receipt: " + spec.file);
      }
    }
    totalBytes += bytes;
    return { ...source, bytes };
  });
  if (!Number.isSafeInteger(totalBytes) || totalBytes > (8 << 20) || !isDeepStrictEqual(rawSources, expectedRows) ||
      expected && !isDeepStrictEqual(manifest, expected)) { throw new Error("CUDA notice-source artifact or worker provenance changed"); }
  auditCudaPackageCopyrights(state.dpcpp, dpcpp.cuda.packages, dpcpp.cuda.licenses);
  return { path: state.noticeRoot, manifest: state.noticeManifest, manifestSha256: filesAudit.manifestSha256,
    files: filesAudit.files, completeNativeNotices: false };
}

/** @typedef {ReturnType<typeof cudaImageOutputs> & Pick<ReturnType<typeof cudaImagesStatePaths>, "linux" | "source126" | "sdk126"> &
 * {dpcpp:import("./native-dpcpp-cuda-inputs").DpcppCudaInputState}} LinuxCudaImageTreeState */

/** @param {LinuxCudaImageTreeState} state @param {...string} extra */
function requireFreshCudaOutputs(state, ...extra) {
  const outputs = [ state.root, state.source126, state.sdk126, state.linux.source, state.linux.sdkRoot, state.handoffRoot, ...extra ];
  ensure(!outputs.some(file => fs.existsSync(file)), "CUDA image producer requires fresh same-run outputs");
}

/** Build the maintained CUDA image and license-source cohort from admitted directories.
 * Transport, tool installation and memory containment belong to the calling frontdoor.
 * @param {LinuxCudaImageTreeState} state @param {string} compiler
 * @param {NodeJS.ProcessEnv} env @param {string} [manifestSha256] */
function buildLinuxCudaImageTree(state, compiler, env, manifestSha256) {
  requireFreshCudaOutputs(state);
  const dpcppInputs = auditDpcppCudaInputs(state.dpcpp, readBuildJson(state.dpcpp.manifest), manifestSha256);
  fs.mkdirSync(state.root, { mode: 0o700 });
  const cohorts = /** @type {const} */ ([
    [ "linux", state.linux.source, state.linux.sdkRoot ], [ "linux-12.6", state.source126, state.sdk126 ],
  ]);
  for (const [ cohort, source ] of cohorts) {
    runNode("scripts/fetch-native-sdk-sources.js", [ "nvrtc-" + cohort, source, "--allow-network" ], env, 15 * 60 * 1000);
  }
  for (const [ cohort, source, sdk ] of cohorts) {
    verifyNvrtcArchives("linux", source, { cohort });
    runNode("scripts/prepare-native-nvrtc-sdk.js", [ cohort, source, sdk ], env, 15 * 60 * 1000);
  }
  const modern = nvrtcSdkInputs("linux", state.linux.sdkRoot, { cohort: "linux" }), baseline = nvrtcSdkInputs("linux", state.sdk126, { cohort: "linux-12.6" });
  const version = spawnSync(compiler, [ "--version" ], { encoding: "utf8", env, timeout: 30000, maxBuffer: 1 << 20 });
  const identity = (version.stdout || "") + (version.stderr || "");
  if (!commandSucceeded(version) || !/2026\.2/.test(identity)) {
    throw new Error("CUDA image worker requires the existing Intel 2026.2 compiler", { cause: version.error });
  }
  const compilerIdentity = path.join(state.root, "icpx-version.txt");
  fs.writeFileSync(compilerIdentity, identity, { flag: "wx", mode: 0o600 });
  const installed = spawnSync("/usr/bin/bash", [ "-euc", '. "$1"; install_cutlass_headers "$2"', "install-cutlass", cutlassInstaller, state.cutlassRoot ],
    { cwd: repo, encoding: "utf8", env, timeout: 10 * 60 * 1000, maxBuffer: 4 << 20 });
  const cutlassLog = path.join(state.root, "cutlass-install.log");
  fs.writeFileSync(cutlassLog, (installed.stdout || "") + (installed.stderr || ""), { flag: "wx", mode: 0o600 });
  if (!commandSucceeded(installed) ||
      fs.readFileSync(state.cutlassMarker, "utf8").trim() !== cutlass.sha256 ||
      !fs.statSync(path.join(state.cutlassInclude, "cute/tensor.hpp")).isFile() || fileHash(state.cutlassLicense) !== cutlass.licenseSha256) {
    throw new Error("Pinned CUTLASS 4.6.1 header installation failed", { cause: installed.error });
  }
  fs.mkdirSync(state.headerRoot, { mode: 0o700 });
  const cudaInclude = path.join(state.dpcpp.cudaRoot, "include");
  for (const pack of [ state.header126, state.header133 ]) {
    runNode("scripts/native-jit-headers.js", [ pack, state.cutlassInclude, cudaInclude ], env, 10 * 60 * 1000);
    ensure(cudaHeaderInputs(pack).manifest["roots"].includes(fs.realpathSync(cudaInclude)),
      "CUDA image header pack lost the admitted CUDA 12.9 toolkit root");
  }
  const common = { cudaInclude, cutlassInclude: state.cutlassInclude,
    cutlassMarker: state.cutlassMarker, cutlassLicense: state.cutlassLicense,
    cudaCopyrightLicenses: dpcppInputs.cuda.licenses.map((/** @type {{path:string}} */ row) => row.path), cudaCopyrightManifest: state.dpcpp.manifest,
    compiler, compilerIdentity, installer: cutlassInstaller };
  const config = { repo, output: state.output, compilers: [
    cudaImageWorkerRecipe(baseline, { ...common, cohort: "linux-12.6", headerPack: state.header126 }),
    cudaImageWorkerRecipe(modern, { ...common, cohort: "linux", headerPack: state.header133 }),
  ], timeoutMs: 30 * 60 * 1000 };
  writeJsonExclusive(state.config, config, 0o600);
  runNode("scripts/build-native-cuda-images.js", [ state.config ], env, 50 * 60 * 1000);
  const admitted = cudaImageInputs(path.join(state.output, imageInclude), repo), result = readBuildJson(state.result),
    compilerRows = admitted.manifest["compilers"], imageRows = admitted.manifest["images"];
  ensure(Array.isArray(compilerRows) && Array.isArray(imageRows) &&
    !compilerRows.some(row => !row || typeof row !== "object" || typeof row.major !== "number" || typeof row.minor !== "number"),
  "CUDA image bundle compiler or image matrix is malformed");
  const compilerVersions = compilerRows.map(row => `${row.major}.${row.minor}`).sort();
  ensure(compilerVersions.join(",") === "12.6,13.3" && result.plannedImages === imageRows.length &&
    result.sourceSha256 === admitted.manifest["sourceSha256"],
  "CUDA image bundle did not admit the exact 12.6/13.3 same-run compiler matrix");
  fs.mkdirSync(state.handoffRoot, { mode: 0o700 });
  const noticePlan = cudaNoticeSourcePlan(state, dpcppInputs, baseline, modern),
    retainedNoticeFiles = retainCudaNoticeSources(state, noticePlan),
    noticeSources = auditCudaNoticeSources(state, dpcppInputs, admitted.manifest, noticePlan);
  if (retainedNoticeFiles.manifestSha256 !== noticeSources.manifestSha256) { throw new Error("CUDA notice-source manifest changed after retention"); }
  for (const name of imageFiles) {
    const source = name === imageResult ? state.result : path.join(state.output, name);
    fs.copyFileSync(source, path.join(state.handoffRoot, name), fs.constants.COPYFILE_EXCL);
  }
  return { noticeSources, images: admitted };
}

/** Restore the pinned CI inputs, invoke the shared producer, then transport its exact outputs.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildLinuxCudaImages(paths) {
  const state = cudaImagesStatePaths(paths, paths.env), env = paths.env;
  const externalDpcppPins = ciLinuxSources.dpcppCudaInputPins(env);
  requireFreshCudaOutputs(state, state.tar);
  const incoming = existingEntry(state.incomingDpcppTar);
  if (!incoming || !isPlainFile(incoming)) { throw new Error("CUDA image producer needs the same-run DPC++/CUDA 12.9 tar"); }
  ciLinuxSources.dpcppSourceArchivePin(state.incomingDpcppTar, externalDpcppPins.bundleSha256);
  extractState(state.incomingDpcppTar, temp, [ state.dpcpp.name ]);
  auditDpcppCudaInputs(state.dpcpp, readBuildJson(state.dpcpp.manifest), externalDpcppPins.manifestSha256);
  fs.unlinkSync(state.incomingDpcppTar);
  ciLinuxSources.provisionOneApi(paths, "/var/tmp/mom-dev-native-cuda-images-" + paths.suffix, 25 * 60 * 1000);
  const compiler = canonicalExecutable("/opt/intel/oneapi/compiler/2026.2/bin/icpx"),
    { noticeSources } = buildLinuxCudaImageTree(state, compiler, env, externalDpcppPins.manifestSha256);
  const { handoffName } = state, packed = packListedState(state.tar, temp, [ handoffName ]),
    members = sortedMembers(packed.members), expected = cudaHandoffMembers(handoffName, noticeSources.files.map(row => path.basename(row.path)));
  if (packed.bytes <= 0 || !isDeepStrictEqual(members, expected)) { throw new Error("CUDA image handoff tar is not the exact include, sidecar and result"); }
  console.log(`[native-ci] CUDA images plus ${noticeSources.files.length} bounded same-run license sources admitted (${packed.bytes} bytes); this subset is not complete native distribution notices or publication qualification.`);
}

/** Derive the complete layout from the live producer or the independent pinned notice list.
 * @param {string} root @param {string[]} [licenses] */
function cudaHandoffMembers(root, licenses = [ ...cudaPackageNames.map(cudaCopyrightName), "nvrtc-12.6-LICENSE.txt",
  "nvrtc-13.3-LICENSE.txt", "nvptxcompiler-13.3-LICENSE.txt", "cutlass-4.6.1-LICENSE.txt" ]) {
  const notices = root + "/notice-sources";
  return [ root, notices, ...imageFiles.map(file => root + "/" + file),
    ...[ "manifest.json", ...licenses ].map(file => notices + "/" + file) ].sort();
}

module.exports = { cudaHandoffMembers, auditCudaNoticeFiles, auditCudaNoticeSources,
  buildLinuxCudaImageTree, buildLinuxCudaImages, cudaCopyrightName, cudaImageWorkerRecipe,
  cudaImagesStatePaths, cudaNoticeSourcePlan, cudaImageOutputs, retainCudaNoticeSources,
  dpcppCudaOutputs, cudaPackageNames, copyDpcppBuildInputs, copyCudaBuildInputs,
  capturePackageCopyright, auditCudaPackageCopyrights,
  cudaToolkitProbeCMakeLists, probeCudaToolkit, preparedDpcppCudaSourceOrigin, dpcppCudaInputsManifest,
  auditDpcppCudaInputs, cudaToolkitProbeRoot, stageDpcppCudaInputs };
