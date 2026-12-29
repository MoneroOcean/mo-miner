"use strict";

// Native CI Linux SDK descriptor, native components and application assembly.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { isDeepStrictEqual } = require("node:util");
const { appendWorkflowOutputs, applicationFiles, boundedStepMs, canonicalExecutable, ciBuildJobs, dpcppCudaManifest,
  ioOpenSslChildTimeout, jsonHash, removeTree, runNode, runNodeProcessGroup, validCiSuffix, admitPinnedArchive,
  availableDiskBytes, extractState, linuxNativeSdkDiskPreflight, listState, memberTree, packListedState, packState,
  restorePinnedState, sortedMembers, safeRelative, tarExpandedBytes, temp } = require("./native-ci-job");
const { chainContext, checkSpace, childEnvironment, ciDeadline, inventory, pinInputs, privateWorkspace,
  remaining, sealArtifacts } = require("./ci/job");
const { canonicalFile } = require("./ci/seal");
const { gpuProfilesSorted: linuxNativeGpuProfiles, buildScopes, hasBuildScope, isPlainFile, isPlainDirectory, existingEntry, hasExactBuildFields, buildFileInputs, verifyBuildDirectoryEntries, fileHash,
  readBuildJson, readBuildJsonSnapshot, checkBuild, boundedInteger, isSha256, writeJsonExclusive, canonicalFile: checkCanonicalFile,
  containedPath, hasBuildDirectoryEntries, walkHandoffTree, isRecord, copyVerifiedFile, verifyStableBuildJson,
  verifyHashes } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { verifyZstdArchive } = require("./fetch-native-sdk-sources");
const { cudaImageInputs } = require("./native-cuda-images");
const { dpcppComponentInputs } = require("./native-dpcpp-component");
const { dpcppCudaInputPins, dpcppCudaInputsStatePaths, dpcppSourceArchivePin, hermesStatePaths, jobRoot,
  openmpStatePaths, provisionOneApi, restoreSources, verifyAcppSource, verifyHermesSource, verifyIoSource,
  verifyLinuxSources, verifyRocmSources, zstdStatePaths, auditHermesSdk, auditOpenmpSdk,
  linuxNativeSdkDescriptorConfig, linuxNativeSdkLldPath, hermesBuildCommand, hermesBuildTools, ioBuildTools,
  ioOpenSslRecipe, linuxCmakeTools, linuxZstdTools, openmpBuildTools, openmpRecipe,
  zstdRecipe } = require("./native-ci-linux-sources");
const { auditDpcppCudaInputs, auditCudaNoticeSources, cudaHandoffMembers,
  cudaImagesStatePaths } = require("./native-dpcpp-cuda-inputs");
const { auditLinuxStaticSdk } = require("./build-native-dpcpp-sdk");
const { linuxLlvmRecipe, linuxLlvmTools, verifyLinuxLlvmAdmission } = require("./build-native-llvm-sdk");
const { linuxSysrootToolchain, linuxSysrootTreeSha256, requireLinuxSysroot, treeDigest } = require("./native-linux-sysroot");
const { acppCudaHipSdkStatePaths, admitLinuxLlvmOutput, auditAcppCudaHipSdk,
  auditRocmHostNoticeSources, prepareRocmHostAdmission } = require("./native-ci-linux-rocm");
const repo = path.resolve(__dirname, "..");
const childDeadlineExpired = "Native component deadline expired before the next child stage";

/** @typedef {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} LinuxCiPaths */

/** Original same-run tars needed to compose (but not build) the public Linux release descriptor.
 * Every producer remains a separate raw artifact; shared /tmp roots are restored only once.
 * @param {LinuxCiPaths} paths @param {NodeJS.ProcessEnv} [environment] */
function linuxNativeSdkDescriptorStatePaths(paths, environment = process.env) {
  const acppSdk = acppCudaHipSdkStatePaths(paths, environment), { acpp, openmp, rocm, cudaInputs: dpcpp } = acppSdk,
    linux = dpcpp.linux, images = cudaImagesStatePaths(paths, environment), dpcppStatic = linuxDpcppStaticStatePaths(paths, environment),
    hermes = hermesStatePaths(paths, environment), zstd = zstdStatePaths(paths), name = paths.linuxSdkDescriptorName,
    root = paths.linuxSdkDescriptorRoot, incoming = path.join(paths.runnerTemp, "incoming"),
    archive = path.join(paths.runnerTemp, "native-linux-sdk-descriptor-" + paths.suffix + ".tar");
  ensure(environment["MOM_NATIVE_LINUX_SDK_DESCRIPTOR_DIR"] === root && path.dirname(root) === temp &&
    fs.realpathSync(paths.runnerTemp) === paths.runnerTemp,
  "Native Linux SDK descriptor root must exactly match this workflow run");
  /** @param {string} file @param {string[]} roots @param {string[]} [expectedMembers] @returns {LinuxNativeSdkDescriptorInput} */
  const input = (file, roots, expectedMembers) => ({
    artifact: path.basename(file), file: path.join(incoming, path.basename(file)), roots, ...(expectedMembers ? { expectedMembers } : {}),
  });
  return { name, root, sdkFile: path.join(root, "sdk.json"), admissionFile: path.join(root, "admission.json"), archive, incoming,
    downloads: path.join(paths.runnerTemp, "downloads"),
    llvmSdk: path.join(paths.output, "sdk"),
    linux, dpcpp, images, dpcppStatic, acpp, acppSdk, hermes, openmp, rocm, zstd, suffix: paths.suffix,
    ioSdk: paths.ioSdk, opensslSdk: paths.opensslSdk, runnerTemp: paths.runnerTemp,
    inputRows: [ input(linux.sourceTar, [ linux.sourceName ]),
      input(dpcpp.sdkTar, [ dpcpp.name ]), input(images.tar, [ images.handoffName ], cudaHandoffMembers(images.handoffName)),
      input(dpcppStatic.sdkTar, [ dpcppStatic.name ]), input(acpp.sourceTar, [ acpp.sourceName ]), input(acppSdk.sdkTar, [ acppSdk.sdkName ]),
      input(hermes.sdkTar, [ hermes.sourceName, hermes.sdkName ]), input(rocm.hostSdkTar, acppSdk.rocmRoots),
      input(openmp.sdkTar, [ paths.sourceName, openmp.sdkName ]), input(zstd.sdkTar, [ zstd.sourceName, zstd.sdkName ]),
      input(ioFinalTar(paths), [ paths.sourceName, paths.ioSourceName, paths.ioSdkName ]) ],
  };
}

/** Validate the exact current-run input tar path and root membership before restoring it.
 * @param {LinuxNativeSdkDescriptorInput} row @param {string} incoming */
function auditLinuxNativeSdkDescriptorInputArchive(row, incoming) {
  ensure(row && path.dirname(row.file) === incoming && path.basename(row.file) === row.artifact && row.artifact.endsWith(".tar") &&
    Array.isArray(row.roots) && row.roots.length && new Set(row.roots).size === row.roots.length &&
    !row.roots.some(name => !safeRelative(name) || name.includes("/")),
  "Native SDK descriptor input archive path or root plan differs");
  const stat = fs.lstatSync(row.file);
  if (!isPlainFile(stat) || stat.size < 1 || !Number.isSafeInteger(stat.size)) {
    throw new Error("Native SDK descriptor input is not a regular raw tar: " + row.artifact);
  }
  const members = sortedMembers(listState(row.file, row.roots)),
    expandedBytes = tarExpandedBytes(row.file, members.length);
  ensure(!row.expectedMembers || isDeepStrictEqual(members, [ ...row.expectedMembers ].sort()),
    "Native SDK descriptor CUDA image artifact must contain exactly its include, sidecar and result");
  return { artifact: row.artifact, bytes: stat.size, expandedBytes, sha256: fileHash(row.file), roots: [ ...row.roots ],
    ...(row.expectedMembers || row.recordMembers ? { members } : {}) };
}

/** @typedef {{artifact: string, file: string, roots: string[], expectedMembers?: string[], recordMembers?: boolean}} LinuxNativeSdkDescriptorInput */
/** @typedef {import("./native-ci-linux-sources").LinuxNativeSdkConfigState} LinuxNativeSdkConfigState */
/** @typedef {Omit<LinuxNativeSdkConfigState, "rocm"> & {rocm:Pick<ReturnType<typeof acppCudaHipSdkStatePaths>["rocm"],
 * "sdkRoot" | "hostSdkName" | "hostSdkRoot" | "hostSdkTar" | "runtimeOutput">, suffix: string, root: string, sdkFile: string, admissionFile: string,
 * incoming: string, downloads: string, inputRows: LinuxNativeSdkDescriptorInput[]}} LinuxNativeSdkDescriptorState */

/** Use the stage's existing lstat snapshot when it must precede other reads.
 * @param {string} directory @param {fs.Stats} [stat] */
function isCanonicalDirectory(directory, stat = fs.lstatSync(directory)) {
  return isPlainDirectory(stat) && fs.realpathSync(directory) === directory;
}

/** Ensure the already restored descriptor remains bound to every current-run tar before compilation.
 * @param {LinuxNativeSdkDescriptorState} state
 * @param {{cc: string, cxx: string}} [tools] @param {string} [linker] */
function auditLinuxNativeSdkDescriptorLineage(state, tools = hermesBuildTools(), linker = linuxNativeSdkLldPath(tools.cxx)) {
  const rootStat = fs.lstatSync(state.root), admissionStat = fs.lstatSync(state.admissionFile), descriptorStat = fs.lstatSync(state.sdkFile),
    incomingStat = fs.lstatSync(state.incoming), { value: admission, sha256: admissionHash } = readBuildJsonSnapshot(state.admissionFile),
    { value: config, sha256: descriptorHash } = readBuildJsonSnapshot(state.sdkFile);
  ensure(isCanonicalDirectory(state.root, rootStat) && isPlainFile(admissionStat) &&
    isPlainFile(descriptorStat) && isCanonicalDirectory(state.incoming, incomingStat) &&
    admission.format === "mom-native-linux-sdk-descriptor-v1" && hasBuildScope(admission, buildScopes.uncompiled) &&
    isDeepStrictEqual(admission.descriptor, { path: state.sdkFile, sha256: descriptorHash }) &&
    Array.isArray(admission.inputArchives) && admission.inputArchives.length === state.inputRows.length &&
    Array.isArray(admission.profiles) && isDeepStrictEqual(admission.profiles.slice().sort(), linuxNativeGpuProfiles),
  "Native application build requires the exact admitted same-run SDK descriptor");
  ensure(hasBuildDirectoryEntries(state.incoming, state.inputRows.map(row => row.artifact)),
    "Native application build inputs contain missing, stale or substituted same-run tars");
  const inputArchives = state.inputRows.map((row, index) => {
    const record = admission.inputArchives[index], stat = fs.lstatSync(row.file);
    const fields = [ "artifact", "bytes", "expandedBytes", "sha256", "roots" ];
    if (row.expectedMembers || row.recordMembers) { fields.push("members"); }
    if (!isPlainFile(stat) || !hasExactBuildFields(record, fields) ||
        record.artifact !== row.artifact || record.bytes !== stat.size || record.sha256 !== fileHash(row.file) ||
        record.expandedBytes < 0 || !Number.isSafeInteger(record.expandedBytes) || !isDeepStrictEqual(record.roots, row.roots) ||
        row.expectedMembers && !isDeepStrictEqual(record.members, [ ...row.expectedMembers ].sort()) ||
        row.recordMembers && !isDeepStrictEqual(record.members, sortedMembers(listState(row.file, row.roots)))) {
      throw new Error("Native application build input differs from descriptor admission: " + row.artifact);
    }
    return { artifact: row.artifact, sha256: record.sha256 };
  });
  const rocmNoticeSources = linuxNativeSdkRocmNoticeSources(state, admission.inputArchives);
  ensure(isDeepStrictEqual(admission.rocmNoticeSources, rocmNoticeSources),
    "Same-run package copyright/source-license lineage differs from descriptor admission");
  const expectedConfig = linuxNativeSdkDescriptorConfig(state, tools, linker),
    linkInputs = admission.selectedLinkInputs, files = linkInputs?.files;
  ensure(hasExactBuildFields(linkInputs, [ "files", "sha256" ]) && isRecord(files) &&
    Object.getPrototypeOf(files) === Object.prototype && Object.hasOwn(files, linker) &&
    Object.keys(files).every(file => file.length <= 4096 && path.isAbsolute(file) && path.resolve(file) === file) &&
    Object.values(files).every(isSha256) && linkInputs.sha256 === jsonHash(JSON.stringify(files)) &&
    fileHash(linker) === files[linker],
  "Native application selected linker differs from descriptor admission");
  // Recompute the producer's exact reserve and size record using its reported free space.
  const disk = admission.diskPreflight, mismatch = "Native application build descriptor or disk preflight differs from current same-run inputs";
  let expectedDisk;
  try {
    expectedDisk = linuxNativeSdkDiskPreflight(expandedBytes(admission.inputArchives), disk?.availableTempBytes, disk?.availableRunnerTempBytes);
  } catch (cause) { throw new Error(mismatch, { cause }); }
  ensure(isDeepStrictEqual(config, expectedConfig) && isDeepStrictEqual(disk, expectedDisk), mismatch);
  const selected = require("./build-native-release").nativeSdkConfig(config, repo);
  ensure(admissionHash === fileHash(state.admissionFile) && descriptorHash === fileHash(state.sdkFile),
    "Native SDK admission or descriptor changed during verification");
  return { admission, admissionHash, descriptorHash, inputArchives, rocmNoticeSources, config, selected };
}

/** Bind package-owned ROCm and hsakmt notice bodies to the admitted same-run ROCm SDK tar.
 * @param {LinuxNativeSdkDescriptorState} state @param {Array<{artifact:string,sha256:string,roots:string[]}>} inputArchives */
function linuxNativeSdkRocmNoticeSources(state, inputArchives) {
  const artifactName = path.basename(state.rocm.hostSdkTar), archive = inputArchives.find(row => row.artifact === artifactName);
  ensure(archive && archive.roots.includes(state.rocm.hostSdkName) && isSha256(archive.sha256),
    "ROCm notice-source handoff is missing its admitted same-run host SDK archive");
  return { ...auditRocmHostNoticeSources(state.rocm), artifact: { name: artifactName, sha256: archive.sha256 }};
}

/** Fresh output for the public Core/five-factory/application frontdoor; SDK roots stay in place.
 * @param {Pick<LinuxCiPaths, "suffix" | "runnerTemp">} paths */
function linuxNativeApplicationStatePaths(paths) {
  const { output: root, configFile } = applicationFiles("linux", paths.runnerTemp, paths.suffix);
  ensure(validCiSuffix(paths.suffix) && path.dirname(root) === temp &&
    path.dirname(configFile) === paths.runnerTemp && root !== configFile && !root.startsWith(configFile + path.sep),
  "Native Linux application output paths differ from the run-scoped plan");
  return { name: path.basename(root), root, configFile };
}

const linuxNativeComponentProfiles = Object.freeze([ "core", ...linuxNativeGpuProfiles ]);

/** Read the six producer-emitted component archive hashes from job outputs.
 * @param {NodeJS.ProcessEnv} [environment] @returns {Record<string,string>} */
function linuxNativeComponentArchivePins(environment = process.env) {
  return Object.fromEntries(linuxNativeComponentProfiles.map(profile => {
    const key = "MOM_NATIVE_LINUX_COMPONENT_" + profile.replaceAll("-", "_").toUpperCase() + "_SHA256",
      sha256 = environment[key] || "";
    ensure(isSha256(sha256), "Native application stage requires all six valid external SHA-256 pins");
    return [ profile, sha256 ];
  }));
}

/** Verify the producer's complete raw component tar before any parser or extractor reads it.
 * @param {string} archive @param {string} expectedSha256 */
function linuxNativeComponentArchiveSha256(archive, expectedSha256) {
  ensure(isSha256(expectedSha256 || "") && path.isAbsolute(archive) && path.resolve(archive) === archive,
    "Native component archive requires an exact external SHA-256 pin and canonical path");
  try { checkCanonicalFile(archive, "Native component archive", { singleLink: true, minBytes: 1, maxBytes: 16 * 1024 ** 3 }); } catch (cause) {
    throw new Error("Native component archive is not a bounded canonical singly-linked regular file", { cause });
  }
  ensure(fileHash(archive) === expectedSha256, "Native component archive differs from its external SHA-256 pin");
  return expectedSha256;
}

/** Verify the external whole-tar pin before checking its exact root and manifest member.
 * @param {{name:string}} state @param {string} archive @param {string} expectedSha256 */
function auditLinuxNativeComponentArchive(state, archive, expectedSha256) {
  const archiveSha256 = linuxNativeComponentArchiveSha256(archive, expectedSha256), members = listState(archive, [ state.name ]);
  if (!members.includes(state.name + "/component.json")) { throw new Error("Native component archive is missing its producer manifest"); }
  return { archiveSha256, members };
}

/** Per-job component roots and handoffs keep producer paths fixed per profile.
 * @param {Pick<LinuxCiPaths, "suffix" | "runnerTemp">} paths @param {string} profile */
function linuxNativeComponentStatePaths(paths, profile) {
  ensure(linuxNativeComponentProfiles.includes(profile), "Select the Linux Core or one exact GPU factory profile");
  const name = "mom-native-linux-component-" + profile + "-" + paths.suffix,
    root = path.join(temp, name), archive = path.join(paths.runnerTemp, "native-linux-component-" + profile + "-" + paths.suffix + ".tar");
  if (!validCiSuffix(paths.suffix) || path.dirname(root) !== temp ||
      path.resolve(root) !== root || path.dirname(archive) !== paths.runnerTemp || path.resolve(archive) !== archive ||
      root === archive || root.startsWith(archive + path.sep)) { throw new Error("Native component paths differ from the run-scoped plan"); }
  return { profile, name, root, archive, incoming: path.join(paths.runnerTemp, "incoming"), downloads: path.join(paths.runnerTemp, "downloads") };
}

/** Canonical component map consumed by the public release frontdoor. @param {string} core @param {Record<string,string>} gpu */
function linuxNativeAssemblyComponents(core, gpu) {
  ensure(typeof core === "string" && path.isAbsolute(core) && hasExactBuildFields(gpu, linuxNativeGpuProfiles) &&
    Object.values(gpu).every(file => typeof file === "string" && path.isAbsolute(file)),
  "Native assembly requires the exact Core and five same-run GPU factory receipts");
  return { core, gpu: Object.fromEntries(linuxNativeGpuProfiles.map(profile => [ profile, gpu[profile] || "" ])) };
}

/** Only the complete producer-admitted component map may be added to the original descriptor.
 * @param {unknown} descriptor @param {{core:string,gpu:Record<string,string>}} components */
function linuxNativeAssemblyConfig(descriptor, components) {
  ensure(isRecord(descriptor) && !Object.hasOwn(descriptor, "components"),
    "Native assembly requires the unchanged admitted source SDK descriptor");
  return { ...descriptor, components: linuxNativeAssemblyComponents(components.core, components.gpu) };
}

/** Hash a bounded regular-file tree without following links or special files. @param {string} root */
function linuxNativeComponentFiles(root) {
  return walkHandoffTree(root, { label: "Native component output", maxDepth: 100000, maxEntries: 200000,
    maxFiles: 100000, allowSymlinks: false, checkRelative: safeRelative },
  (file, relative) => ({ file: relative, bytes: fs.lstatSync(file).size, sha256: fileHash(file) })).files;
}

/** Bind one immutable Core/factory result tree to its source descriptor and original SDK tars.
 * @param {{profile:string,name:string,root:string,archive:string}} state
 * @param {string} descriptorHash @param {string} admissionHash @param {Array<{artifact:string,sha256:string}>} inputArchives
 * @param {{receipt:string,sha256:string,object:string,objectSha256:string}} producer */
function writeLinuxNativeComponentManifest(state, descriptorHash, admissionHash, inputArchives, producer) {
  ensure(!fs.lstatSync(state.root).isSymbolicLink() && fs.statSync(state.root).isDirectory() &&
    isSha256(descriptorHash) && isSha256(admissionHash) &&
    producer && safeRelative(producer.receipt) && isSha256(producer.sha256) &&
    path.isAbsolute(producer.object) && isSha256(producer.objectSha256) &&
    Array.isArray(inputArchives) && inputArchives.length === 11 && inputArchives.every(row => row && isSha256(row.sha256)),
  "Native component receipt inputs are incomplete or malformed");
  const receipt = path.join(state.root, producer.receipt), object = producer.object;
  ensure(!path.relative(state.root, receipt).startsWith("..") && containedPath(state.root, object) &&
    fileHash(receipt) === producer.sha256 && fileHash(object) === producer.objectSha256,
  "Native component producer receipt or object changed before handoff");
  const manifest = { format: "mom-native-linux-component-v1", profile: state.profile,
    descriptor: { sha256: descriptorHash }, admission: { sha256: admissionHash },
    inputArchives: inputArchives.map(row => ({ artifact: row.artifact, sha256: row.sha256 })),
    producer: { receipt: producer.receipt, sha256: producer.sha256, object, objectSha256: producer.objectSha256 },
    files: linuxNativeComponentFiles(state.root), buildOnly: true, publicationQualified: false };
  writeJsonExclusive(path.join(state.root, "component.json"), manifest, 0o600);
  return manifest;
}

/** Move the exact run-scoped artifact set into disjoint descriptor, SDK and component paths.
 * @param {LinuxCiPaths} paths @param {string[]} [profiles] */
function partitionLinuxNativeDownloads(paths, profiles = []) {
  ensure(new Set(profiles).size === profiles.length && !profiles.some(profile => !linuxNativeComponentProfiles.includes(profile)),
    "Native component download plan contains an unknown or duplicate GPU profile");
  const state = linuxNativeSdkDescriptorStatePaths(paths, paths.env), componentIncoming = path.join(paths.runnerTemp, "component-incoming"),
    descriptorName = path.basename(state.archive), components = profiles.map(profile => linuxNativeComponentStatePaths(paths, profile)),
    componentNames = components.map(row => path.basename(row.archive)),
    expected = [ descriptorName, ...state.inputRows.map(row => row.artifact), ...componentNames ].sort();
  // native-job.yml downloads every artifact flat into incoming/; move that set aside first so it is
  // partitioned (and checked) exactly like a separate downloads directory.
  if (!existingEntry(state.downloads) && existingEntry(state.incoming)?.isDirectory()) {
    fs.renameSync(state.incoming, state.downloads);
  }
  const downloadsStat = existingEntry(state.downloads);
  ensure(downloadsStat && isCanonicalDirectory(state.downloads, downloadsStat) &&
    hasBuildDirectoryEntries(state.downloads, expected) &&
    ![ state.incoming, state.archive, componentIncoming ].some(existingEntry),
  "Native run handoff is missing, stale, or contains substituted artifacts");
  fs.mkdirSync(state.incoming, { mode: 0o700 });
  if (profiles.length) { fs.mkdirSync(componentIncoming, { mode: 0o700 }); }
  for (const name of expected) {
    const source = path.join(state.downloads, name), stat = fs.lstatSync(source);
    if (!isPlainFile(stat) || stat.size < 1) { throw new Error("Native artifact handoff contains a non-regular archive: " + name); }
    const destination = name === descriptorName ? state.archive : componentNames.includes(name) ? path.join(componentIncoming, name) : path.join(state.incoming, name);
    fs.renameSync(source, destination);
  }
  fs.rmdirSync(state.downloads);
  return { descriptor: state, componentIncoming, components,
    componentArchives: Object.fromEntries(components.map(row => [ row.profile, path.join(componentIncoming, path.basename(row.archive)) ])) };
}

/** @param {{expandedBytes: number}[]} archives */
function expandedBytes(archives) { return archives.reduce((sum, row) => sum + row.expandedBytes, 0); }

/** Recheck both filesystems at each boundary, including after SDK restoration.
 * @param {{runnerTemp: string}} paths @param {number} bytes */
function checkDisk(paths, bytes) {
  return linuxNativeSdkDiskPreflight(bytes, availableDiskBytes(temp), availableDiskBytes(paths.runnerTemp));
}

/** Reserve the role's build time both at admission and when starting compiler setup.
 * @param {LinuxCiPaths} paths @param {"component" | "assembly"} role */
function provisionLinuxBuilder(paths, role) {
  const component = role === "component", reserveMs = (component ? 10 : 20) * 60_000,
    key = component ? "MOM_NATIVE_COMPONENT_DEADLINE_EPOCH" : "MOM_NATIVE_APPLICATION_DEADLINE_EPOCH",
    epoch = paths.env[key] || "", remainingMs = Number(epoch) * 1000 - Date.now();
  ensure(/^\d{10}$/.test(epoch) && boundedInteger(remainingMs, reserveMs, 60 * 60_000), component ?
    "Native component job deadline is malformed, expired, or lacks build time" :
    "Native application deadline is malformed, expired, or cannot cover compiler provisioning and assembly");
  provisionOneApi(paths, "/var/tmp/mom-dev-native-" + role + "-" + paths.suffix,
    boundedStepMs(Number(epoch) * 1000, 15 * 60_000, reserveMs, childDeadlineExpired));
  return epoch;
}

/** Components and final assembly restore the same SDK before admitting their own inputs.
 * @param {ReturnType<typeof linuxNativeSdkDescriptorStatePaths>} state
 * @param {Pick<LinuxCiPaths, "env" | "runnerTemp">} paths */
function restoreLinuxSdkLineage(state, paths) {
  extractState(state.archive, temp, [ state.name ]);
  restoreLinuxNativeSdkDescriptorInputs(state);
  prepareRocmHostAdmission(paths, state.rocm);
  return auditLinuxNativeSdkDescriptorLineage(state);
}

/** Canonical ordering is part of the producer digest, independent of file discovery order.
 * @param {Record<string,string>} hashes */
function sortedFilePins(hashes) {
  const files = Object.fromEntries(Object.entries(hashes).sort(([ a ], [ b ]) => a.localeCompare(b)));
  return { files, sha256: jsonHash(JSON.stringify(files)) };
}

/** Re-admit descriptor and original input-tar hashes from the preceding same-run producer job.
 * The descriptor job already ran all producer audits; here public builders revalidate their selected inputs.
 * @param {ReturnType<typeof linuxNativeSdkDescriptorStatePaths>} state
 * @param {Pick<LinuxCiPaths, "env" | "runnerTemp">} paths
 * @param {ReturnType<typeof auditLinuxNativeSdkDescriptorInputArchives>} [auditedArchives] */
function restoreLinuxNativeDescriptorHandoff(state, paths, auditedArchives = undefined) {
  const archiveStat = existingEntry(state.archive);
  ensure(!existingEntry(state.root) && archiveStat && isPlainFile(archiveStat) &&
    fs.realpathSync(state.archive) === state.archive,
  "Native component stage needs a fresh descriptor root and the exact partitioned descriptor tar");
  const archives = auditedArchives || auditLinuxNativeSdkDescriptorInputArchives(state, paths.env),
    disk = checkDisk(state, expandedBytes(archives));
  for (const row of archives) {
    const source = state.inputRows.find(item => item.artifact === row.artifact), stat = source && fs.lstatSync(source.file);
    if (!source || !stat || !isPlainFile(stat) || stat.size !== row.bytes || fileHash(source.file) !== row.sha256) {
      throw new Error("Native SDK handoff changed after preflight: " + row.artifact);
    }
  }
  const lineage = restoreLinuxSdkLineage(state, paths), { admission, selected } = lineage;
  ensure(isDeepStrictEqual(admission.inputArchives, archives) &&
    isDeepStrictEqual(admission.profiles, linuxNativeGpuProfiles) && !Object.hasOwn(lineage.config, "components"),
  "Native component stage requires the exact admitted same-run SDK descriptor and original archives");
  const linked = require("./build-native-release").nativeSdkLinkInputs(selected.sdk);
  verifyLinuxCudaImageLinkInputs(admission.cudaImages, linked.cudaImageInputs);
  ensure(isDeepStrictEqual(admission.selectedLinkInputs, sortedFilePins(linked.hashes)) &&
    isDeepStrictEqual(admission.sourceReceipts, linked.sources),
  "Restored component SDK inputs differ from the original descriptor admission");
  return { ...lineage, state, linked, archives, disk };
}

/** Run exactly one maintained Core or GPU factory builder and retain its original outputs unchanged.
 * @param {LinuxCiPaths} paths @param {string} profile */
function buildLinuxNativeComponent(paths, profile) {
  const component = linuxNativeComponentStatePaths(paths, profile);
  ensure(![ component.root, component.archive ].some(existingEntry), "Native component output already exists");
  const { descriptor } = partitionLinuxNativeDownloads(paths),
    preflightArchives = auditLinuxNativeSdkDescriptorInputArchives(descriptor, paths.env);
  checkDisk(paths, expandedBytes(preflightArchives));
  const epoch = provisionLinuxBuilder(paths, "component"),
    handoff = restoreLinuxNativeDescriptorHandoff(descriptor, paths, preflightArchives);
  fs.mkdirSync(component.root, { mode: 0o700 }); fs.mkdirSync(path.join(component.root, "logs"));
  const { buildLinuxComponent } = require("./build-native-release"),
    environment = { ...paths.env, MOM_BUILD_JOBS: ciBuildJobs(paths.env) },
    buildTimeout = Math.min(35 * 60_000, Number(epoch) * 1000 - Date.now() - 5 * 60_000);
  ensure(Number.isSafeInteger(buildTimeout) && buildTimeout >= 5 * 60_000,
    "Native component deadline leaves insufficient bounded build time");
  const buildDeadline = Date.now() + buildTimeout;
  const timedSpawn = /** @type {typeof spawnSync} */ ((command, args, options) => spawnSync(command, args,
    { ...options, timeout: boundedStepMs(buildDeadline, buildTimeout, 0, childDeadlineExpired) }));
  const { receipt, object } = buildLinuxComponent(handoff.selected.sdk, profile, component.root, environment,
    handoff.linked.cudaImageInputs, { spawn: timedSpawn, ci: true });
  const producer = { receipt: path.relative(component.root, receipt), sha256: fileHash(receipt), object,
      objectSha256: fileHash(object) }, inputArchives = handoff.inputArchives;
  writeLinuxNativeComponentManifest(component, handoff.descriptorHash, handoff.admissionHash, inputArchives, producer);
  const { members } = packListedState(component.archive, temp, [ component.name ]);
  ensure(members.includes(component.name + "/component.json") &&
    fileHash(receipt) === producer.sha256 && fileHash(object) === producer.objectSha256,
  "Native component artifact changed during same-run packaging");
  console.log(`[native-ci] Built only ${profile} with its maintained public producer; no executable ran or was publication-qualified (${members.length} members).`);
}

/** Verify an extracted component tree and its exact tar member set before app assembly.
 * @param {{profile:string,name:string,root:string,admissionFile:string}} state
 * @param {{descriptor:{sha256:string}}} sdkAdmission
 * @param {Array<{artifact:string,sha256:string}>} inputArchives @param {string[]} archiveMembers */
function auditLinuxNativeComponentTree(state, sdkAdmission, inputArchives, archiveMembers) {
  const rootStat = fs.lstatSync(state.root), manifestFile = path.join(state.root, "component.json"),
    manifestStat = fs.lstatSync(manifestFile), manifest = readBuildJson(manifestFile),
    mismatch = "Native component tree is not bound to this exact SDK descriptor";
  ensure(isCanonicalDirectory(state.root, rootStat) && isPlainFile(manifestStat) &&
    hasExactBuildFields(manifest, [ "format", "profile", "descriptor", "admission", "inputArchives", "producer",
      "files", "buildOnly", "publicationQualified" ]) &&
    manifest.format === "mom-native-linux-component-v1" && manifest.profile === state.profile &&
    manifest.buildOnly === true && manifest.publicationQualified === false, mismatch);
  const { descriptor, admission, producer } = manifest;
  ensure(hasExactBuildFields(descriptor, [ "sha256" ]) && descriptor.sha256 === sdkAdmission.descriptor.sha256 &&
    hasExactBuildFields(admission, [ "sha256" ]) && admission.sha256 === fileHash(state.admissionFile) &&
    isDeepStrictEqual(manifest.inputArchives, inputArchives) && Array.isArray(manifest.files) &&
    hasExactBuildFields(producer, [ "receipt", "sha256", "object", "objectSha256" ]) &&
    typeof producer.receipt === "string" && isSha256(producer.sha256) &&
    typeof producer.object === "string" && path.isAbsolute(producer.object) &&
    isSha256(producer.objectSha256), mismatch);
  const rows = /** @type {Array<{file:string,bytes:number,sha256:string}>} */ (manifest.files);
  ensure(rows.every(row => hasExactBuildFields(row, [ "file", "bytes", "sha256" ]) && safeRelative(row.file) &&
    Number.isSafeInteger(row.bytes) && row.bytes >= 0 && isSha256(row.sha256)) &&
    rows.map(row => row.file).sort().join("\0") === rows.map(row => row.file).join("\0") &&
    !rows.some(row => row.file === "component.json"),
  "Native component file manifest is malformed or unsorted");
  const current = linuxNativeComponentFiles(state.root).filter(row => row.file !== "component.json");
  ensure(isDeepStrictEqual(current, rows), "Native component files changed after the producer handoff");
  const expectedMembers = memberTree([ state.name + "/component.json", ...rows.map(row => state.name + "/" + row.file) ]),
    actualMembers = sortedMembers(archiveMembers);
  if (!isDeepStrictEqual(actualMembers, [ ...expectedMembers ].sort())) { throw new Error("Native component tar contains extra, missing or substituted members"); }
  const receipt = path.join(state.root, producer.receipt), object = path.resolve(producer.object),
    message = "Native component producer receipt or compiled object changed after handoff";
  ensure(safeRelative(producer.receipt) && !path.relative(state.root, receipt).startsWith("..") &&
    containedPath(state.root, object) && fileHash(object) === producer.objectSha256, message);
  const { value: record } = readBuildJsonSnapshot(receipt, undefined, { sha256: producer.sha256, message });
  if (state.profile === "core") {
    ensure(producer.receipt === "core/inputs.json" && object === path.join(state.root, "core/cpu-core.a") &&
      record.gpu === true && record.portable === true && record.objectSha256 === producer.objectSha256,
    "Native Core handoff is not the maintained portable Core producer output");
  } else {
    ensure(producer.receipt === "gpu/" + state.profile + "/result.json" &&
      record.factory === "mom_native_gpu_" + state.profile.replaceAll("-", "_") && record.object === object,
    "Native GPU handoff does not contain its exact maintained factory receipt");
  }
  return { state, manifest, manifestSha256: fileHash(manifestFile), producer, files: current, members: actualMembers };
}

/** Preflight all inputs before provisioning. Keep each component's pin and members through SDK restoration.
 * @param {LinuxCiPaths} paths */
function restoreLinuxApplicationInputs(paths) {
  const pins = linuxNativeComponentArchivePins(paths.env),
    { descriptor, components, componentIncoming, componentArchives } =
      partitionLinuxNativeDownloads(paths, [ ...linuxNativeComponentProfiles ]),
    output = linuxNativeApplicationStatePaths(paths);
  ensure(![ output.root, output.configFile ].some(existingEntry),
    "Native Linux application stage refuses existing output paths");
  const inputArchives = auditLinuxNativeSdkDescriptorInputArchives(descriptor, paths.env),
    names = components.map(row => path.basename(row.archive)),
    checkNames = () => ensure(hasBuildDirectoryEntries(componentIncoming, names),
      "Native assembly requires exactly one Core and five same-run GPU component archives");
  checkNames();
  const rows = components.map(state => {
    const archive = componentArchives[state.profile] || "",
      { archiveSha256, members } = auditLinuxNativeComponentArchive(state, archive, pins[state.profile] || "");
    return { state, archive, archiveSha256, members, expandedBytes: tarExpandedBytes(archive, members.length) };
  });
  const expanded = expandedBytes(rows), disk = checkDisk(paths, expandedBytes(inputArchives) + expanded);
  provisionLinuxBuilder(paths, "assembly");
  const lineage = restoreLinuxSdkLineage(descriptor, paths),
    sdkPins = inputArchives.map(({ artifact, sha256 }) => ({ artifact, sha256 }));
  ensure(isDeepStrictEqual(sdkPins, lineage.inputArchives),
    "Same-run SDK archives changed between disk preflight and producer admission");

  checkNames();
  checkDisk(paths, expanded);
  const archives = rows.map(({ state, archive, archiveSha256, members }) => {
    linuxNativeComponentArchiveSha256(archive, archiveSha256);
    extractState(archive, temp, [ state.name ]);
    const admitted = auditLinuxNativeComponentTree({ ...state, admissionFile: descriptor.admissionFile },
      lineage.admission, lineage.inputArchives, members);
    ensure(admitted.manifest.admission.sha256 === lineage.admissionHash && fileHash(archive) === archiveSha256,
      "Native component archive or admission changed during restoration");
    return { ...admitted, archive, archiveSha256 };
  });
  return { descriptor, output, disk, lineage, archives };
}

/** The only compilation entrypoint for this CI stage is the maintained release builder.
 * @param {LinuxNativeSdkDescriptorState} descriptor
 * @param {ReturnType<typeof linuxNativeApplicationStatePaths>} output @param {string} deadlineEpoch @param {number} [nowMs] */
function linuxNativeApplicationBuildCommand(descriptor, output, deadlineEpoch, nowMs = Date.now()) {
  ensure(path.isAbsolute(descriptor.sdkFile) && path.isAbsolute(output.root) && path.dirname(output.root) === temp &&
    path.resolve(output.root) === output.root && output.root !== descriptor.root && !output.root.startsWith(descriptor.root + path.sep) &&
    !descriptor.inputRows.some(row => row.roots.some(root => output.root === path.join(temp, root) || output.root.startsWith(path.join(temp, root) + path.sep))),
  "Native application output must be a new path outside every admitted SDK input");
  ensure(/^\d{10}$/.test(deadlineEpoch) && Number.isSafeInteger(nowMs) && nowMs >= 0,
    "Native application stage needs its valid job-start deadline");
  const remainingMs = Number(deadlineEpoch) * 1000 - nowMs;
  if (remainingMs < 5 * 60 * 1000) { throw new Error("Less than five minutes remain in the native application job budget"); }
  return { script: "scripts/build-release.js", args: [ "--native", descriptor.sdkFile, output.root ], timeoutMs: Math.min(50 * 60 * 1000, remainingMs) };
}

/** Admit the unpacked release-frontdoor entrypoint and its original producer receipt.
 * @param {LinuxNativeSdkDescriptorState} descriptor
 * @param {ReturnType<typeof linuxNativeApplicationStatePaths>} output
 * @param {string} expectedConfigHash */
function auditLinuxNativeApplicationEntrypoint(descriptor, output, expectedConfigHash) {
  const root = output.root;
  ensure(path.isAbsolute(root) && path.dirname(root) === temp && path.resolve(root) === root &&
    safeRelative(output.name) && !output.name.includes("/") && !output.name.includes("\\") &&
    output.name === path.basename(root) && root === path.join(temp, output.name),
  "Native application output must be the exact run-scoped canonical directory");
  ensure(isCanonicalDirectory(root), "Native application output root must be a canonical directory");
  const binary = path.join(root, "mom"), producerFile = path.join(root, "result.json"),
    entrypointFile = path.join(root, "entrypoint.json"), descriptorHash = fileHash(descriptor.sdkFile);
  ensure(descriptorHash === expectedConfigHash, "Native application descriptor changed during the build");
  // Source-only prerequisite stages must not import runtime tests or their hash vectors.
  const admitted = require("./check-native-release").admitCandidate(entrypointFile, "linux", "x64"),
    { value: producer, hash: producerHash } = admitted.producer,
    { entryRecord: entry, entryHash: entrypointHash, artifactHash: binaryHash } = admitted;
  ensure(admitted.artifact === binary && admitted.source === binary &&
    entry["configFile"] === descriptor.sdkFile && entry["configHash"] === expectedConfigHash &&
    producer.application && typeof producer.application === "object" && producer.application.application === true &&
    producer.application.entrypoint === "mom.js" && producer.application.buildOnly === true,
  "Native application receipt must bind the unpacked build-only executable and exact descriptor");
  ensure(hasExactBuildFields(entry, [ "version", "target", "configFile", "configHash", "source", "artifact",
    "recipe", "componentHashes", "producerReceipt", "buildOnly", "publicationQualified" ]) &&
    isRecord(entry["recipe"]) && isDeepStrictEqual(entry["componentHashes"], { [producerFile]: producerHash }),
  "Native release entrypoint does not bind the exact unpacked application, descriptor and producer receipt");
  ensure(fileHash(descriptor.sdkFile) === descriptorHash && fileHash(producerFile) === producerHash &&
    fileHash(entrypointFile) === entrypointHash && fileHash(binary) === binaryHash,
  "Native application inputs changed during entrypoint admission");
  return { binary, binaryHash, producerFile, producerHash, entrypointFile, entrypointHash };
}

/** Assemble six unchanged producer outputs through the maintained public frontdoor; only the app is built here.
 * @param {LinuxCiPaths} paths */
function buildLinuxNativeApplication(paths) {
  const { descriptor, output, disk, lineage, archives } = restoreLinuxApplicationInputs(paths),
    core = archives.find(row => row.state.profile === "core"),
    gpu = Object.fromEntries(archives.filter(row => row !== core).map(({ state, producer }) =>
      [ state.profile, path.join(state.root, producer.receipt) ]));
  if (!core) { throw new Error("Missing admitted same-run Core output"); }
  const config = linuxNativeAssemblyConfig(lineage.config, { core: path.resolve(core.producer.object), gpu }),
    configBytes = JSON.stringify(config, null, 2) + "\n", configHash = jsonHash(configBytes);
  fs.writeFileSync(output.configFile, configBytes, { flag: "wx", mode: 0o600 });
  const assemblyDescriptor = { ...descriptor, sdkFile: output.configFile },
    command = linuxNativeApplicationBuildCommand(assemblyDescriptor, output, paths.env["MOM_NATIVE_APPLICATION_DEADLINE_EPOCH"] || "");
  runNode(command.script, command.args, paths.env, command.timeoutMs);
  ensure(fileHash(descriptor.sdkFile) === lineage.descriptorHash &&
    fileHash(descriptor.admissionFile) === lineage.admissionHash && fileHash(output.configFile) === configHash &&
    lineage.inputArchives.every(row => fileHash(path.join(descriptor.incoming, row.artifact)) === row.sha256) &&
    archives.every(({ archive, archiveSha256, state, manifestSha256, files }) =>
      fileHash(archive) === archiveSha256 && fileHash(path.join(state.root, "component.json")) === manifestSha256 &&
      isDeepStrictEqual(linuxNativeComponentFiles(state.root).filter(row => row.file !== "component.json"), files)),
  "Same-run SDK inputs, component outputs or derived config changed during application build");
  const admitted = auditLinuxNativeApplicationEntrypoint(assemblyDescriptor, output, configHash),
    configCopy = path.join(output.root, "sdk-components.json");
  copyVerifiedFile(output.configFile, configCopy, configHash, "Native Linux assembly config");
  const assemblyFile = path.join(output.root, "native-assembly.json"), assembly = { format: "mom-native-linux-assembly-v1",
    descriptor: { path: descriptor.sdkFile, sha256: lineage.descriptorHash }, admission: { path: descriptor.admissionFile, sha256: lineage.admissionHash },
    inputArchives: lineage.inputArchives, rocmNoticeSources: lineage.rocmNoticeSources,
    derivedConfig: { file: "sdk-components.json", sha256: configHash },
    componentArchives: archives.map(({ state, archiveSha256, manifestSha256 }) =>
      ({ profile: state.profile, sha256: archiveSha256, manifestSha256 })),
    application: { sha256: admitted.binaryHash, entrypointSha256: admitted.entrypointHash, receiptSha256: admitted.producerHash },
    buildOnly: true, publicationQualified: false };
  writeJsonExclusive(assemblyFile, assembly, 0o600);
  // Assembly provenance stays local. application-bind seals the raw executable and compact receipts for upload.
  verifyStableBuildJson(assemblyFile, assembly, "Native Linux assembly receipt");
  verifyStableBuildJson(configCopy, config, "Native Linux assembly config");
  verifyHashes({ [admitted.binary]: admitted.binaryHash, [admitted.producerFile]: admitted.producerHash,
    [admitted.entrypointFile]: admitted.entrypointHash, [descriptor.sdkFile]: lineage.descriptorHash,
    [descriptor.admissionFile]: lineage.admissionHash, [output.configFile]: configHash }, "Native application input or output changed during assembly: ");
  console.log(`[native-ci] Assembled the same-run Core and five GPU factories through the public build-only frontdoor; only the controller/application was linked, no executable ran or release was published (${disk.buildReserveBytes} byte build reserve).`);
}

/** Check every same-run raw tar before restoring any source or SDK root. All consumers get the
 * static SDK pin directly from its producer, independently of the descriptor's archive inventory.
 * @param {ReturnType<typeof linuxNativeSdkDescriptorStatePaths>} state @param {NodeJS.ProcessEnv} environment */
function auditLinuxNativeSdkDescriptorInputArchives(state, environment) {
  ensure(isCanonicalDirectory(state.incoming),
    "Native Linux SDK descriptor inputs must be in the canonical run-scoped incoming directory");
  ensure(hasBuildDirectoryEntries(state.incoming, state.inputRows.map(row => row.artifact)),
    "Native Linux SDK descriptor has missing, stale, or substituted same-run input tars");
  const name = path.basename(state.dpcppStatic.sdkTar), pin = environment["MOM_NATIVE_LINUX_DPCPP_STATIC_BUNDLE_SHA256"] || "";
  admitPinnedArchive(path.join(state.incoming, name), pin);
  const archives = state.inputRows.map(row => auditLinuxNativeSdkDescriptorInputArchive(row, state.incoming));
  ensure(archives.find(row => row.artifact === name)?.sha256 === pin, "Static DPC++ SDK changed during archive admission");
  return archives;
}

/** Restore each canonical root once; later tars still have their full root inventory checked.
 * @param {ReturnType<typeof linuxNativeSdkDescriptorStatePaths>} state */
function restoreLinuxNativeSdkDescriptorInputs(state) {
  const roots = [ ...new Set(state.inputRows.flatMap(row => row.roots)) ], restored = new Set();
  for (const name of roots) {
    if (existingEntry(path.join(temp, name))) { throw new Error("Native Linux SDK descriptor refuses an ambient restored root: " + name); }
  }
  for (const row of state.inputRows) {
    const selected = row.roots.filter(name => !restored.has(name));
    if (selected.length) { extractState(row.file, temp, row.roots, selected); }
    for (const name of selected) { restored.add(name); }
  }
  if (restored.size !== roots.length) { throw new Error("Native Linux SDK descriptor did not restore every exact same-run root"); }
}

/** Re-admit the relocatable CUDA-image include; its original header/tool paths remain provenance metadata.
 * @param {{images: ReturnType<typeof cudaImagesStatePaths>}} state
 * @param {ReturnType<typeof auditDpcppCudaInputs>} dpcppInputs */
function auditLinuxNativeSdkDescriptorCudaImages(state, dpcppInputs) {
  const include = path.join(state.images.handoffRoot, "cuda-images.inc"),
    sidecar = include + ".json", resultFile = path.join(state.images.handoffRoot, "result.json"),
    admitted = cudaImageInputs(include, repo), manifest = admitted.manifest, result = readBuildJson(resultFile),
    versions = Array.isArray(result.compilerVersions) ? [ ...result.compilerVersions ].sort() : [], images = manifest["images"],
    // cudaImageInputs already validated each complete header-pack record; project its provenance only.
    headerPacks = /** @type {Record<string, {path: string, files: Record<string, string>, manifest: {sha256: string, count: number, bytes: number}}>} */ (manifest["headerPacks"]);
  ensure(Array.isArray(images) && hasExactBuildFields(result, [ "format", "include", "sidecar", "compilerVersions", "plannedImages", "embeddedBytes", "sourceSha256" ]) &&
    result.format === "mom-cuda-image-build-v1" && result.include === path.join(state.images.output, "cuda-images.inc") &&
    result.sidecar === path.join(state.images.output, "cuda-images.inc.json") && versions.join(",") === "12.6,13.3" &&
    Number.isSafeInteger(result.plannedImages) && result.plannedImages === images.length &&
    Number.isSafeInteger(result.embeddedBytes) && result.embeddedBytes === manifest["resourceBytes"] &&
    result.sourceSha256 === manifest["sourceSha256"] &&
    hasExactBuildFields(headerPacks, [ "12.6", "13.3" ]),
  "CUDA image result does not bind the exact same-run 12.6/13.3 sidecar and image matrix");
  const noticeSources = auditCudaNoticeSources(state.images, dpcppInputs, manifest);
  return { include, includeSha256: admitted.files[include], sidecar, sidecarSha256: admitted.files[sidecar],
    result: resultFile, resultSha256: fileHash(resultFile), compilerVersions: versions, plannedImages: result.plannedImages,
    embeddedBytes: result.embeddedBytes, sourceSha256: result.sourceSha256,
    headerPacks: Object.fromEntries(Object.entries(headerPacks).map(([ version, row ]) => [ version, {
      originalPath: row.path, includeSha256: row.files[row.path], sidecarSha256: row.files[row.path + ".json"],
      sha256: row.manifest.sha256, count: row.manifest.count, bytes: row.manifest.bytes,
    }])), headerPackPayloadsRetained: false, noticeSources };
}

/** The recorded image matrix and the link receipt must describe the same admitted files.
 * @param {Pick<ReturnType<typeof auditLinuxNativeSdkDescriptorCudaImages>, "include" | "includeSha256" | "sidecar" | "sidecarSha256"> | undefined} images
 * @param {Record<string, string> | undefined} linkInputs */
function verifyLinuxCudaImageLinkInputs(images, linkInputs) {
  ensure(images?.includeSha256 && images.sidecarSha256 && linkInputs?.[images.include] === images.includeSha256 &&
    linkInputs?.[images.sidecar] === images.sidecarSha256,
  "CUDA image include or sidecar differs from the admitted link inputs");
}

/** Compose the maintained release descriptor after all original public producers pass admission.
 * This emits no Core/factory result and is not a built or runtime-qualified application. @param {LinuxCiPaths} paths */
function buildLinuxNativeSdkDescriptor(paths) {
  const state = linuxNativeSdkDescriptorStatePaths(paths, paths.env);
  if ([ state.root, state.archive ].some(file => fs.lstatSync(file, { throwIfNoEntry: false }))) {
    throw new Error("Native Linux SDK descriptor stage refuses an existing output");
  }
  const externalDpcppPins = dpcppCudaInputPins(paths.env),
    dpcppInputTar = path.join(state.incoming, path.basename(state.dpcpp.sdkTar));
  dpcppSourceArchivePin(dpcppInputTar, externalDpcppPins.bundleSha256);
  const inputArchives = auditLinuxNativeSdkDescriptorInputArchives(state, paths.env);
  ensure(inputArchives.find(row => row.artifact === path.basename(state.dpcpp.sdkTar))?.sha256 === externalDpcppPins.bundleSha256,
    "DPC++/CUDA descriptor input differs from its external same-run bundle pin");
  const diskPreflight = checkDisk(state, expandedBytes(inputArchives));
  restoreLinuxNativeSdkDescriptorInputs(state);
  dpcppSourceArchivePin(dpcppInputTar, externalDpcppPins.bundleSha256);
  checkDisk(state, 0);
  ensure(state.rocm.llvmSdkRoot === paths.sdkRoot && state.rocm.llvmSdkName === paths.sdkName &&
    state.llvmSdk === state.rocm.llvmSdk && state.inputRows.some(row => row.roots.includes(state.rocm.llvmSdkName)),
  "Same-run ROCm host handoff must retain the exact audited main LLVM SDK root");
  const git = canonicalExecutable("/usr/bin/git");
  runNode("scripts/fetch-native-sdk-sources.js", [ "verify-build", paths.source ], paths.env, 2 * 60 * 1000);
  verifyIoSource(paths);
  verifyLinuxSources(paths, state.linux, git);
  verifyAcppSource(paths, state.acpp, git);
  verifyHermesSource(paths, state.hermes, git);
  verifyRocmSources(paths, state.rocm, git);
  verifyZstdArchive(state.zstd.source);
  const sourceSha256 = inputArchives.find(row => row.artifact === path.basename(state.linux.sourceTar))?.sha256 || "",
    manifest = dpcppCudaManifest(state.dpcpp.manifest, externalDpcppPins.manifestSha256, sourceSha256),
    cudaInputs = auditDpcppCudaInputs(state.dpcpp, manifest, externalDpcppPins.manifestSha256),
    cudaImages = auditLinuxNativeSdkDescriptorCudaImages(state, cudaInputs),
    component = dpcppComponentInputs(state.dpcppStatic.staticComponent);
  // Existing signed Intel installation is needed to re-admit producer tool fingerprints.
  provisionOneApi(paths, "/var/tmp/mom-dev-native-linux-sdk-descriptor-" + paths.suffix, 30 * 60 * 1000);
  admitLinuxLlvmOutput(paths);
  prepareRocmHostAdmission(paths, state.rocm);
  const hermesTools = hermesBuildTools(), openmpTools = openmpBuildTools(), acppTools = { cc: hermesTools.cc, cxx: hermesTools.cxx };
  auditHermesSdk(state.hermes, hermesTools, ciBuildJobs(paths.env), linuxSysrootToolchain(paths.env));
  auditOpenmpSdk(state.openmp, openmpTools);
  auditAcppCudaHipSdk(state.acppSdk, acppTools, externalDpcppPins.manifestSha256);
  const ioOpenSsl = auditIoOpenSsl(paths), config = linuxNativeSdkDescriptorConfig(state, hermesTools),
    { nativeSdkConfig, nativeSdkLinkInputs } = require("./build-native-release"), selected = nativeSdkConfig(config, repo),
    linked = nativeSdkLinkInputs(selected.sdk);
  verifyLinuxCudaImageLinkInputs(cudaImages, linked.cudaImageInputs);
  ensure(isDeepStrictEqual(Object.keys(config.sdkSources).sort(), [ "acpp", "cudaImages", "hermes", "openmpSdk", "rocm", "zstd" ].sort()) &&
    linked.sources && isDeepStrictEqual(Object.keys(linked.sources).sort(), [ "acpp", "cudaImages", "hermes", "openmp", "openssl", "rocm", "zstd" ].sort()) &&
    ioOpenSsl.io.libraries.length && ioOpenSsl.openssl.libraries.length && component.sdkObjects.length &&
    component.files[path.join(state.dpcppStatic.staticComponent, "component.json")] && cudaInputs.cuda?.headers?.files,
  "Native Linux SDK descriptor did not admit the complete five-profile source cohort");
  for (const row of state.inputRows) {
    const record = inputArchives.find(item => item.artifact === row.artifact);
    if (!record || record.sha256 !== fileHash(row.file)) { throw new Error("Same-run SDK descriptor input tar changed during admission: " + row.artifact); }
  }
  const rocmNoticeSources = linuxNativeSdkRocmNoticeSources(state, inputArchives);
  fs.mkdirSync(state.root, { mode: 0o700 });
  writeJsonExclusive(state.sdkFile, config, 0o600);
  const admission = { format: "mom-native-linux-sdk-descriptor-v1",
    descriptor: { path: state.sdkFile, sha256: fileHash(state.sdkFile) }, inputArchives, diskPreflight,
    profiles: selected.keys.slice().sort(), sourceReceipts: linked.sources,
    selectedLinkInputs: sortedFilePins(linked.hashes),
    dpcppComponent: { root: state.dpcppStatic.staticComponent, receipt: path.join(state.dpcppStatic.staticComponent, "component.json"),
      sdkObjects: component.sdkObjects,
      filesSha256: sortedFilePins(component.files).sha256 },
    dpcppCudaInputs: { manifest: state.dpcpp.manifest, sha256: fileHash(state.dpcpp.manifest), packageVersions: cudaInputs.cuda.packages },
    cudaImages, rocmNoticeSources, ...buildScopes.uncompiled };
  writeJsonExclusive(state.admissionFile, admission, 0o600);
  packListedState(state.archive, temp, [ state.name ]);
  console.log("[native-ci] Composed and admitted the same-run five-profile Linux SDK descriptor; no Core/factories were built, no executable ran, no release was published.");
}


/** Keep the absolute paths recorded by the producer receipts and the SDK descriptor.
 * @param {Pick<ReturnType<typeof import("./native-ci-linux-sources").ciPaths>, "suffix" | "runnerTemp">} paths
 * @param {NodeJS.ProcessEnv} [environment] */
function linuxDpcppStaticStatePaths(paths, environment = process.env) {
  checkBuild(validCiSuffix(paths.suffix), "Invalid Linux static DPC++ CI suffix");
  const dpcpp = dpcppCudaInputsStatePaths(paths, environment),
    { name, root } = jobRoot("LINUX_DPCPP_STATIC", paths.suffix, environment, "Native Linux static DPC++ root must exactly match this workflow run", paths.runnerTemp),
    staticOutput = path.join(root, "static-dpcpp-sdk");
  return { linux: dpcpp.linux, dpcpp, name, root, staticOutput, staticComponent: staticOutput + ".component",
    sdkTar: path.join(paths.runnerTemp, "native-linux-dpcpp-static-" + paths.suffix + ".tar"),
    inputTars: [
      { file: dpcpp.linux.incomingTar, root: dpcpp.linux.sourceName, pin: "MOM_NATIVE_LINUX_SOURCE_BUNDLE_SHA256" },
      { file: path.join(paths.runnerTemp, "incoming", path.basename(dpcpp.sdkTar)), root: dpcpp.name,
        pin: "MOM_NATIVE_LINUX_DPCPP_CUDA_BUNDLE_SHA256" },
    ]};
}

/** Only the parent can publish the final bundle hash. Keep inputs pinned through the last tar check.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
async function buildLinuxDpcppStatic(paths) {
  const env = childEnvironment(paths.env), state = linuxDpcppStaticStatePaths(paths, env),
    jobs = Number(ciBuildJobs(env)), { manifestSha256 } = dpcppCudaInputPins(env),
    sourceSha256 = env["MOM_NATIVE_LINUX_SOURCE_BUNDLE_SHA256"] || "";
  checkBuild(isSha256(sourceSha256), "Linux static DPC++ needs the external source bundle SHA-256 pin");
  const context = chainContext(paths.env), epoch = String(context.deadlineEpoch), deadline = context.deadlineEpoch * 1000;
  checkBuild(context.runnerTemp === paths.runnerTemp && context.suffix === paths.suffix, "Linux static DPC++ job identity differs");
  const inputRoots = state.inputTars.map(row => path.join(temp, row.root));
  checkBuild(![ state.root, state.sdkTar, ...inputRoots ].some(file => fs.lstatSync(file, { throwIfNoEntry: false })),
    "Linux static DPC++ CI requires new run-scoped roots");
  verifyBuildDirectoryEntries(path.join(paths.runnerTemp, "incoming"), state.inputTars.map(row => path.basename(row.file)),
    "Linux static DPC++ downloads");
  for (const row of state.inputTars) {
    restorePinnedState(row.file, env[row.pin] || "", [ row.root ], temp, 8 * 1024 ** 3, cap => remaining(epoch, cap), { reverify: true });
  }
  verifyLinuxSources({ env }, state.linux, canonicalExecutable("/usr/bin/git"));
  auditDpcppCudaInputs(state.dpcpp, dpcppCudaManifest(state.dpcpp.manifest, manifestSha256, sourceSha256), manifestSha256);
  for (const row of state.inputTars) { fs.unlinkSync(row.file); }
  fs.mkdirSync(state.root, { mode: 0o700 });
  const verifyRoot = privateWorkspace(state.root), sysroot = requireLinuxSysroot(env),
    verifyInputs = pinInputs([ ...inputRoots, sysroot.receipt, sysroot.toolchain, sysroot.compilerConfig ], epoch);
  provisionOneApi({ ...paths, env }, "/var/tmp/mom-dev-native-linux-dpcpp-static-" + paths.suffix, remaining(epoch, 25 * 60 * 1000));
  const tools = linuxCmakeTools(), toolHashes = buildFileInputs(Object.values(tools));
  function verify() {
    checkSpace(paths.runnerTemp);
    verifyRoot();
    verifyInputs(epoch);
    checkBuild(treeDigest(sysroot.root).sha256 === linuxSysrootTreeSha256 && isDeepStrictEqual(buildFileInputs(Object.values(tools)), toolHashes),
      "Linux static DPC++ sysroot or compiler tools changed");
  }
  verify();
  runNodeProcessGroup("scripts/build-native-dpcpp-sdk.js", [ state.linux.preparedReceipt, state.dpcpp.dpcppRoot,
    state.dpcpp.cudaRoot, state.staticOutput, tools.cmake, tools.ninja, String(jobs), tools.cc, tools.cxx ], env,
  remaining(epoch, 50 * 60 * 1000));
  verify();
  verifyBuildDirectoryEntries(state.root, [ "static-dpcpp-sdk", "static-dpcpp-sdk.component" ], "Static DPC++ state");
  const before = inventory(state.root, deadline);
  auditLinuxStaticSdk(state.linux.preparedReceipt, state.dpcpp.dpcppRoot, state.dpcpp.cudaRoot, state.staticOutput, tools, jobs);
  checkSpace(paths.runnerTemp, before.archiveUpperBound);
  await sealArtifacts(context, epoch, { bundle: state.sdkTar }, ({ bundle }) => {
    packState(bundle, temp, [ state.name ], remaining(epoch, 30 * 60 * 1000));
    const archive = canonicalFile(bundle, "Linux static DPC++ SDK");
    listState(bundle, [ state.name ], remaining(epoch, 5 * 60 * 1000));
    verify();
    checkBuild(inventory(state.root, deadline).digest === before.digest, "Linux static DPC++ state changed during audit or packing");
    return { bundle_sha256: archive.hash() };
  });
  console.log("[native-ci] Built and audited the static Linux DPC++ runtime SDK without executing it.");
}

/** Export, re-admit, pack, and publish a Linux LLVM handoff bundle.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths
 * @param {{workRoot: string, mkdirRoot: string, bundle: string, archive: string, tarRoot: string, maxBytes: number,
 *   packTimeoutMs?: number, existsError: string, boundError: string, exportFn: () => string,
 *   admitFn: (expectation: {handoffSha256: string}) => unknown,
 *   outputs: (archiveSha256: string, handoffSha256: string) => Record<string, string>, summary: string}} spec */
function packLlvmHandoff(paths, spec) {
  for (const file of [ spec.workRoot, spec.archive ]) { checkBuild(!existingEntry(file), spec.existsError); }
  fs.mkdirSync(spec.mkdirRoot, { recursive: true, mode: 0o700 });
  const handoffSha256 = spec.exportFn(), expectation = { handoffSha256 };
  spec.admitFn(expectation);
  const { bytes, members } = packListedState(spec.archive, spec.workRoot, [ spec.tarRoot ], spec.packTimeoutMs);
  checkBuild(bytes <= spec.maxBytes && tarExpandedBytes(spec.archive, members.length) <= spec.maxBytes, spec.boundError);
  spec.admitFn(expectation);
  const values = spec.outputs(fileHash(spec.archive), handoffSha256);
  appendWorkflowOutputs(paths.env, values);
  if (paths.env["GITHUB_STEP_SUMMARY"]) { fs.appendFileSync(paths.env["GITHUB_STEP_SUMMARY"], spec.summary); }
  return { ...values, bytes };
}

/** Export only source-built host tools needed by Windows LLVM, not the Linux build tree.
 * Full SDK admission runs on this producer; the consumer admits an explicitly selected subset.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildLinuxLlvmToolsCi(paths) {
  const name = "native-linux-llvm-tools-" + paths.suffix,
    workRoot = path.join(paths.runnerTemp, "mom-native-linux-llvm-tools-" + paths.suffix),
    bundle = path.join(workRoot, name), archive = path.join(paths.runnerTemp, name + ".tar"),
    { exportLinuxLlvmTools, linuxLlvmToolHandoffInputs } = require("./native-linux-llvm-tools");
  return packLlvmHandoff(paths, {
    workRoot, mkdirRoot: workRoot, bundle, archive, tarRoot: name, maxBytes: 1024 ** 3, packTimeoutMs: 5 * 60 * 1000,
    existsError: "Linux LLVM tool export refuses an existing same-run output",
    boundError: "Linux LLVM tool export exceeded its one-GiB transport bound",
    exportFn: () => { exportLinuxLlvmTools(paths.output, bundle); return fileHash(path.join(bundle, "handoff.json")); },
    admitFn: expectation => linuxLlvmToolHandoffInputs(bundle, expectation),
    outputs: (archiveSha256, handoffSha256) => ({ tools_bundle_sha256: archiveSha256, tools_handoff_sha256: handoffSha256 }),
    summary: "### Selected Linux LLVM host tools\n" +
      "- The fully admitted source-built SDK supplied only Windows LLVM's public host-tool closure, the locked source archive, and unchanged producer receipts.\n" +
      "- The consumer verifies this hash-bound same-run subset; it does not re-admit or receive the complete Linux SDK/build tree. No application or runtime qualification is claimed.\n",
  });
}

/** Export the public installed LLVM prefix and unchanged admission receipts for Linux consumers.
 * The full source/build/SDK state artifact remains separate for Windows host tools.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildLinuxLlvmSdkHandoff(paths) {
  const name = "native-linux-llvm21-installed-sdk-" + paths.suffix,
    workRoot = path.join(paths.runnerTemp, "llvm-installed-sdk-export-" + paths.suffix),
    bundle = path.join(workRoot, paths.sdkName, "linux-llvm21-sdk"),
    archive = path.join(paths.runnerTemp, name + ".tar"),
    { exportLinuxLlvmSdk, linuxLlvmSdkHandoffInputs } = require("./native-linux-llvm-tools");
  return { ...packLlvmHandoff(paths, {
    workRoot, mkdirRoot: path.join(workRoot, paths.sdkName), bundle, archive, tarRoot: paths.sdkName, maxBytes: 16 * 1024 ** 3,
    existsError: "Linux installed LLVM SDK handoff refuses an existing same-run output",
    boundError: "Linux installed LLVM SDK handoff exceeded its transport bound",
    exportFn: () => exportLinuxLlvmSdk(paths.output, bundle).handoffSha256,
    admitFn: expectation => linuxLlvmSdkHandoffInputs(bundle, expectation),
    outputs: (archiveSha256, handoffSha256) => ({ llvm_sdk_handoff_sha256: handoffSha256, bundle_sha256: archiveSha256 }),
    summary: "- Linux consumers receive a separate installed-prefix handoff, externally pinned by its unchanged manifest; the full source/build/SDK state remains available to Windows host-tool composition.\n",
  }), bundle };
}

/** Cold-build the Linux LLVM SDK in one job: one source restore and oneAPI provisioning, then the
 * maintained configure, build-phase, install and audit order without intermediate state transfers.
 * Each child keeps its existing cap and is also bounded by the job deadline.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildLinuxLlvmCi(paths) {
  const env = paths.env, deadlineMs = ciDeadline(env) * 1000;
  restoreSources(paths);
  provisionOneApi(paths);
  if (!reuseCachedLinuxLlvm(paths)) {
    fs.mkdirSync(paths.sdkRoot, { mode: 0o700 });
    const recipe = linuxLlvmRecipe(paths.source, paths.output, linuxLlvmTools, env["MOM_BUILD_JOBS"] || "");
    for (const step of [ recipe.configure, ...recipe.build, recipe.install, recipe.audit ]) {
      runNode(step.script, step.args, env,
        boundedStepMs(deadlineMs, step.timeout, 0, "Linux LLVM SDK job deadline leaves no time for the next child"));
    }
  }
  packState(path.join(paths.runnerTemp, "native-linux-llvm21-sdk-" + paths.suffix + ".tar"), temp, [ paths.sourceName, paths.sdkName ]);
}

/** An SDK root that actions/cache restored is reused only when the full public admission passes against
 * the current recipe, tools and pinned source archive; otherwise it is removed and rebuilt.
 * @param {Pick<ReturnType<typeof import("./native-ci-linux-sources").ciPaths>, "sdkRoot" | "output">} paths @returns {boolean} */
function reuseCachedLinuxLlvm(paths) {
  if (!fs.existsSync(paths.sdkRoot)) { return false; }
  try {
    verifyLinuxLlvmAdmission(paths.output);
    console.log("[native-ci] Reusing the cached Linux LLVM SDK after full admission");
    return true;
  } catch (error) {
    console.warn("[native-ci] Cached Linux LLVM SDK failed admission and is rebuilt: " + (error instanceof Error ? error.message : String(error)));
    removeTree(paths.sdkRoot);
    return false;
  }
}


/** @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function ioFinalTar(paths) {
  return path.join(paths.runnerTemp, "native-linux-io-openssl-sdk-" + paths.suffix + ".tar");
}

/** Verify both SDK receipts and exact original inputs before any same-run SDK state is retained.
 * @param {import("./native-ci-linux-sources").IoPaths & {env:NodeJS.ProcessEnv}} paths
 * @param {number} [verifyTimeoutMs] */
function auditIoOpenSsl(paths, verifyTimeoutMs = 2 * 60 * 1000) {
  runNode("scripts/fetch-native-sdk-sources.js", [ "verify-build", paths.source ], paths.env, verifyTimeoutMs);
  verifyIoSource(paths);
  const recipe = ioOpenSslRecipe(paths, ioBuildTools(), Number(ciBuildJobs(paths.env)));
  return { io: recipe.auditIo(), openssl: recipe.auditOpenSsl() };
}

/** Restore and verify the same-run IO/OpenSSL sources, then build both original static SDKs.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildIoOpenSsl(paths) {
  const deadlineEpoch = paths.env["MOM_NATIVE_IO_OPENSSL_DEADLINE_EPOCH"] || "";
  ioOpenSslChildTimeout(deadlineEpoch, 60 * 60 * 1000, Date.now(), 5 * 60 * 1000);
  restoreSources(paths, deadlineEpoch);
  provisionOneApi(paths, "/var/tmp/mom-dev-native-io-openssl-" + paths.suffix,
    ioOpenSslChildTimeout(deadlineEpoch, 15 * 60 * 1000, Date.now(), 5 * 60 * 1000));
  const recipe = ioOpenSslRecipe(paths, ioBuildTools(), Number(ciBuildJobs(paths.env)));
  for (const file of [ "/usr/bin/python3", "/usr/bin/ld" ]) { canonicalExecutable(file); }
  if (fs.existsSync(paths.ioSdkRoot)) { throw new Error("Native I/O/OpenSSL SDK output already exists"); }
  fs.mkdirSync(paths.ioSdkRoot, { mode: 0o700 });
  writeJsonExclusive(paths.opensslTools, recipe.config, 0o600);
  for (const command of [ recipe.io, recipe.openssl ]) {
    runNodeProcessGroup(command.script, command.args, paths.env,
      ioOpenSslChildTimeout(deadlineEpoch, 45 * 60 * 1000, Date.now(), 5 * 60 * 1000));
  }
  auditIoOpenSsl(paths, ioOpenSslChildTimeout(deadlineEpoch, 2 * 60 * 1000));
  packState(ioFinalTar(paths), temp, [ paths.sourceName, paths.ioSourceName, paths.ioSdkName ],
    ioOpenSslChildTimeout(deadlineEpoch, 5 * 60 * 1000));
}

/** Restore same-run Hermes source and build/audit the original static SDK with explicit tools.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildHermesSdk(paths) {
  const state = hermesStatePaths(paths), git = canonicalExecutable("/usr/bin/git");
  extractState(state.incomingTar, temp, [ state.sourceName ]);
  verifyHermesSource(paths, state, git);
  fs.unlinkSync(state.incomingTar);
  provisionOneApi(paths, "/var/tmp/mom-dev-native-hermes-" + paths.suffix);
  const tools = hermesBuildTools();
  const toolchain = linuxSysrootToolchain(paths.env), command = hermesBuildCommand(state, tools, ciBuildJobs(paths.env), toolchain);
  runNode(command.script, command.args, paths.env, 55 * 60 * 1000);
  auditHermesSdk(state, tools, ciBuildJobs(paths.env), toolchain);
  packState(state.sdkTar, temp, [ state.sourceName, state.sdkName ]);
}

/** Restore the original same-run archive, build with the signed Intel 2026.2 compiler and retain the complete admitted SDK root. @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildZstdSdk(paths) {
  const state = zstdStatePaths(paths);
  extractState(state.incomingTar, temp, [ state.sourceName ]);
  verifyZstdArchive(state.source);
  fs.unlinkSync(state.incomingTar);
  provisionOneApi(paths, "/var/tmp/mom-dev-native-zstd-" + paths.suffix);
  produceArchiveSdk(paths.env, state, zstdRecipe(state, linuxZstdTools()), 25 * 60 * 1000);
}

/** Restore the same-run source state, provision Intel 2026.2 within a separate budget, and build only static libomp.a.
 * @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function buildOpenmpSdk(paths) {
  const state = openmpStatePaths(paths);
  if (fs.existsSync(state.sdkRoot) || fs.existsSync(state.toolsFile)) { throw new Error("Native OpenMP SDK output or tool descriptor already exists"); }
  restoreSources(paths);
  provisionOneApi(paths, "/var/tmp/mom-dev-native-openmp-" + paths.suffix, 40 * 60 * 1000);
  const recipe = openmpRecipe(state, openmpBuildTools(), Number(ciBuildJobs(paths.env)));
  produceArchiveSdk(paths.env, state, recipe, 10 * 60 * 1000);
  listState(state.sdkTar, [ state.sourceName, state.sdkName ]);
}

/** @param {NodeJS.ProcessEnv} env @param {ReturnType<typeof openmpStatePaths | typeof zstdStatePaths>} state
 * @param {ReturnType<typeof openmpRecipe | typeof zstdRecipe>} recipe @param {number} timeout */
function produceArchiveSdk(env, state, recipe, timeout) {
  writeJsonExclusive(state.toolsFile, recipe.config, 0o600);
  try {
    runNode(recipe.command.script, recipe.command.args, env, timeout);
    recipe.audit();
    packState(state.sdkTar, temp, [ state.sourceName, state.sdkName ]);
  } finally {
    fs.unlinkSync(state.toolsFile);
  }
}

module.exports = { admitLinuxLlvmOutput, auditIoOpenSsl, buildHermesSdk, buildIoOpenSsl, buildLinuxDpcppStatic,
  buildLinuxLlvmCi, buildLinuxLlvmSdkHandoff, buildLinuxLlvmToolsCi, buildOpenmpSdk, buildZstdSdk,
  ioFinalTar, linuxDpcppStaticStatePaths, reuseCachedLinuxLlvm,  auditLinuxNativeApplicationEntrypoint, auditLinuxNativeComponentArchive, auditLinuxNativeComponentTree,
  auditLinuxNativeSdkDescriptorCudaImages, auditLinuxNativeSdkDescriptorInputArchive, auditLinuxNativeSdkDescriptorInputArchives,
  verifyLinuxCudaImageLinkInputs,
  auditLinuxNativeSdkDescriptorLineage, buildLinuxNativeApplication, buildLinuxNativeComponent, buildLinuxNativeSdkDescriptor,
  linuxNativeApplicationBuildCommand, linuxNativeApplicationStatePaths, linuxNativeAssemblyComponents, linuxNativeAssemblyConfig,
  linuxNativeComponentArchivePins, linuxNativeComponentProfiles, linuxNativeComponentStatePaths,
  linuxNativeGpuProfiles, linuxNativeSdkDescriptorConfig, linuxNativeSdkDescriptorStatePaths,
  linuxNativeSdkLldPath, linuxNativeSdkRocmNoticeSources,
  partitionLinuxNativeDownloads, restoreLinuxNativeDescriptorHandoff,
  writeLinuxNativeComponentManifest };
