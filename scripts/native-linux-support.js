"use strict";

// Linux support SDK recipes. Adapters own acquisition, reuse, process isolation and transport.
const fs = require("node:fs"), path = require("node:path");
const { isDeepStrictEqual } = require("node:util");
const { libdrmPin, nativeLibdrmInputs } = require("./build-native-libdrm");
const { canonicalExecutable, runNode } = require("./native-ci-job");
const { hasExactBuildFields, isRecord, fileHash, readBuildJson } = require("./build-source-inputs");
const { ioPins, nativeIoInputs } = require("./build-native-io");
const { nativeOpenSslInputs, opensslPin } = require("./build-native-openssl");
const { verifyZstdArchive } = require("./fetch-native-sdk-sources");
const { linuxLlvmTools } = require("./build-native-llvm-sdk");
const { hermesSdkPlan } = require("./build-native-hermes");
const { zstdPin, nativeZstdInputs } = require("./build-native-zstd");
const { nativeHermesInputs } = require("./native-release-sdk-inputs");
const { nativeOpenmpInputs } = require("./build-native-openmp-sdk");
const repo = path.resolve(__dirname, "..");

/** CI tools and the shared support producers require canonical executable identities.
 * The LLVM CLI itself keeps the invocation aliases in its plan. */
function linuxHostCompilers() {
  return { cc: canonicalExecutable(linuxLlvmTools.cc), cxx: canonicalExecutable(linuxLlvmTools.cxx) };
}

function linuxCmakeTools() {
  return { cmake: canonicalExecutable(linuxLlvmTools.cmake), ninja: canonicalExecutable(linuxLlvmTools.ninja),
    ...linuxHostCompilers() };
}

function hermesBuildTools() { return { ...linuxCmakeTools(), git: canonicalExecutable("/usr/bin/git") }; }

/** Return the exact public producer command for the fetched bare Git root, not its cohort parent.
 * @param {{source:string,sdkRoot:string}} state @param {ReturnType<typeof hermesBuildTools>} tools @param {string} jobs
 * @param {string} [toolchain] the glibc sysroot's CMake toolchain file */
function hermesBuildCommand(state, tools, jobs, toolchain) {
  const source = path.join(state.source, "roots/hermes");
  hermesSdkPlan(source, state.sdkRoot, tools, Number(jobs), "linux", toolchain);
  return { script: "scripts/build-native-hermes.js", args: [ source, state.sdkRoot, tools.git, tools.cmake, tools.cc,
    tools.cxx, tools.ninja, jobs ]};
}

/** Accept only the producer's canonical absolute patch location; tool paths and every hash stay exact.
 * @param {unknown} fingerprints @param {ReturnType<typeof hermesBuildTools>} tools @param {string[]} patches */
function assertHermesSdkFingerprints(fingerprints, tools, patches) {
  const toolNames = [ "cc", "cmake", "cxx", "git", "ninja" ], knownPatches = [ "runtime/hermes-host-rejections.patch" ];
  const canonicalAbsolute = (/** @type {unknown} */ value) => typeof value === "string" && value.length <= 4096 &&
    path.isAbsolute(value) && path.resolve(value) === value &&
    !Array.from(value).some(char => char.charCodeAt(0) < 32 || char.charCodeAt(0) >= 127 && char.charCodeAt(0) <= 159);
  if (!isRecord(fingerprints) || !hasExactBuildFields(tools, toolNames) ||
      !isDeepStrictEqual(patches, knownPatches) || !Object.values(tools).every(canonicalAbsolute)) {
    throw new Error("Hermes SDK fingerprint plan is not the known bounded tool/patch set");
  }
  const recordedPaths = Object.keys(fingerprints),
    toolPaths = Object.values(tools), aliases = /** @type {Record<string, string>} */ ({}),
    allowed = new Set(toolPaths);
  if (new Set(toolPaths).size !== toolPaths.length || recordedPaths.some(file => !canonicalAbsolute(file))) {
    throw new Error("Hermes SDK fingerprints contain duplicate or noncanonical paths");
  }
  for (const relative of patches) {
    const suffix = "/" + relative, matches = recordedPaths.filter(file => file.endsWith(suffix));
    if (matches.length !== 1) {
      throw new Error("Hermes SDK must record exactly one canonical path for each source patch");
    }
    const sourcePath = matches[0] || "";
    if (allowed.has(sourcePath)) { throw new Error("Hermes SDK patch identity collides with a tool fingerprint"); }
    allowed.add(sourcePath);
    aliases[relative] = sourcePath;
  }
  if (recordedPaths.length !== allowed.size || recordedPaths.some(file => !allowed.has(file))) {
    throw new Error("Hermes SDK fingerprints contain unknown or missing tool/patch entries");
  }
  for (const file of toolPaths) {
    if (fingerprints[file] !== fileHash(file)) { throw new Error("Hermes SDK tool fingerprint changed: " + file); }
  }
  for (const [ relative, sourcePath ] of Object.entries(aliases)) {
    if (fingerprints[sourcePath] !== fileHash(path.join(repo, relative))) {
      throw new Error("Hermes SDK patch fingerprint changed: " + relative);
    }
  }
}

/** Use the shared strict SDK admission; add only run-specific tool and command-plan identity.
 * @param {{source:string,sdkRoot:string}} state @param {ReturnType<typeof hermesBuildTools>} tools @param {string} jobs
 * @param {string} [toolchain] the glibc sysroot's CMake toolchain file */
function auditHermesSdk(state, tools, jobs, toolchain) {
  const command = hermesBuildCommand(state, tools, jobs, toolchain), receiptPath = path.join(state.sdkRoot,
      "result.json"),
    receipt = readBuildJson(receiptPath), before = readBuildJson(path.join(state.sdkRoot, "before.json")),
    plan = hermesSdkPlan(command.args[0] || "", state.sdkRoot, tools, Number(jobs), "linux", toolchain);
  nativeHermesInputs(receiptPath);
  assertHermesSdkFingerprints(receipt.fingerprints, tools, plan.patches);
  if (!isDeepStrictEqual(before.configure, plan.configure) || !isDeepStrictEqual(before.compile, plan.compile)) {
    throw new Error("Native Hermes SDK does not record this run's explicit Intel tools and producer command plan");
  }
  return receipt;
}

/** Keep descriptor keys in producer order. The serialized config is hashed. */
function linuxOpenSslTools() {
  return { ar: canonicalExecutable("/usr/bin/ar"), cc: canonicalExecutable(linuxLlvmTools.cc),
    make: canonicalExecutable("/usr/bin/make"), perl: canonicalExecutable("/usr/bin/perl"),
    ranlib: canonicalExecutable("/usr/bin/ranlib"), tar: canonicalExecutable("/usr/bin/tar") };
}

function linuxZstdTools() {
  return { ar: canonicalExecutable("/usr/bin/ar"), cc: canonicalExecutable(linuxLlvmTools.cc),
    make: canonicalExecutable("/usr/bin/make"), mkdir: canonicalExecutable("/usr/bin/mkdir"),
    tar: canonicalExecutable("/usr/bin/tar") };
}

/** @typedef {{source:string, archive:string, sdkRoot:string, toolsFile:string}} ArchiveState */

/** @param {Record<string,string>} tools */
function toolFingerprints(tools) {
  return Object.fromEntries(Object.entries(tools).map(([ key, path ]) => [ key, { path, sha256: fileHash(path) }]));
}

/** @param {ArchiveState} state @param {ReturnType<typeof linuxZstdTools>} tools */
function zstdRecipe(state, tools) {
  return { command: { script: "scripts/build-native-zstd.js", args: [ state.archive, state.sdkRoot, state.toolsFile ]},
    config: { version: 1, jobs: 4, tools }, audit: () => auditZstdSdk(state, tools, state.toolsFile) };
}

/** Reuse producer admission, then join its original-input path to this run's verified acquisition.
 * @param {Omit<ArchiveState, "toolsFile">} state @param {ReturnType<typeof linuxZstdTools>} tools
 * @param {string} toolsFile
 * @param {{verifyArchive?: typeof verifyZstdArchive, sdkInputs?: typeof nativeZstdInputs}} [readers] */
function auditZstdSdk(state, tools, toolsFile, readers = {}) {
  const fetched = (readers.verifyArchive || verifyZstdArchive)(state.source), archive = fetched.archives?.["zstd"],
    sdk = (readers.sdkInputs || nativeZstdInputs)(state.sdkRoot), record = readBuildJson(sdk.receipt),
    expectedTools = toolFingerprints(tools);
  if (!archive || archive.path !== state.archive || archive.sha256 !== zstdPin.sha256 ||
      record.archive?.path !== archive.path || record.archive.sha256 !== archive.sha256 ||
      sdk.archive !== path.join(state.sdkRoot, "lib/libzstd.a") || record.config?.sha256 !== fileHash(toolsFile) ||
      record.plan?.jobs !== 4 || !isDeepStrictEqual(record.tools, expectedTools) ||
      sdk.files?.[state.archive] !== archive.sha256 || sdk.files?.[sdk.receipt] !== sdk.receiptSha256 ||
      !/^[0-9a-f]{64}$/.test(sdk.files?.[sdk.archive] || "")) {
    throw new Error("Native zstd SDK does not bind this run's pinned archive, descriptor, tools and SDK root");
  }
  return sdk;
}

function openmpBuildTools() {
  const { cc, cmake, cxx, ninja } = linuxCmakeTools();
  return { cc, cmake, cxx, ninja, readelf: canonicalExecutable("/usr/bin/readelf"),
    tar: canonicalExecutable("/usr/bin/tar") };
}

/** @param {ArchiveState} state @param {ReturnType<typeof openmpBuildTools>} tools @param {number} jobs */
function openmpRecipe(state, tools, jobs) {
  const args = [ state.archive, state.sdkRoot, state.toolsFile ];
  return { command: { script: "scripts/build-native-openmp-sdk.js", args },
    config: { version: 1, jobs, tools }, audit: () => auditOpenmpSdk(state, tools) };
}

/** Reuse full producer admission, then bind the artifact to this exact same-run source handoff.
 * @param {Omit<ArchiveState,"toolsFile">} state @param {Record<string,string>} tools */
function auditOpenmpSdk(state, tools) {
  const sdk = nativeOpenmpInputs(state.sdkRoot), record = readBuildJson(sdk.receipt),
    expectedTools = toolFingerprints(tools);
  if (record.archive.path !== state.archive || record.fetchReceipt.path !== path.join(state.source, "fetch.json") ||
      ![ 2, 4 ].includes(record.plan.jobs) || !isDeepStrictEqual(record.tools, expectedTools) ||
      sdk.archive !== path.join(state.sdkRoot, "sdk/libomp.a") || sdk.files[state.archive] !== record.archive.sha256 ||
      sdk.files[sdk.receipt] !== sdk.receiptSha256 || sdk.files[sdk.archive] !== record.sdk.sha256) {
    throw new Error("Static OpenMP SDK does not bind this run's pinned archive, tools and ACPP handoff path");
  }
  return sdk;
}

/** @typedef {{ioSource:string, ioSdk:string, source:string, opensslSdk:string, opensslTools:string}} IoPaths */

function ioBuildTools() {
  return { cmake: canonicalExecutable("/usr/bin/cmake"), ninja: canonicalExecutable("/usr/bin/ninja"),
    openssl: linuxOpenSslTools() };
}

/** Separate readers permit local resume between the producers. Always recheck both after OpenSSL.
 * @param {IoPaths} paths @param {ReturnType<typeof ioBuildTools>} tools @param {number} jobs */
function ioOpenSslRecipe(paths, tools, jobs) {
  const libuv = path.join(paths.ioSource, ioPins.libuv.directory + ".tar.gz"),
    zlib = path.join(paths.ioSource, ioPins.zlib.directory + ".tar.gz"),
    archive = path.join(paths.source, "openssl-" + opensslPin.version + ".tar.gz"),
    config = { version: 1, jobs, tools: tools.openssl };
  function auditIo() {
    const io = nativeIoInputs(paths.ioSdk, "linux"), receipt = readBuildJson(io.receipt),
      inputs = { [libuv]: ioPins.libuv.sha256, [zlib]: ioPins.zlib.sha256 },
      fingerprints = Object.fromEntries([ tools.cmake, tools.openssl.cc, tools.ninja ].map(file =>
        [ file, fileHash(file) ]));
    if (receipt.target !== "linux" || receipt.buildOnly !== true || receipt.publicationQualified !== false ||
        !isDeepStrictEqual(receipt.inputs, inputs) || !isDeepStrictEqual(receipt.fingerprints, fingerprints) ||
        Object.entries(inputs).some(([ file, hash ]) => fileHash(file) !== hash) ||
        io.libraries.length !== 2 || io.libraries.some(file => !fs.statSync(file).isFile())) {
      throw new Error("Native I/O SDK does not bind this run's pinned source archives and exact tool paths");
    }
    return io;
  }
  function auditOpenSsl() {
    const sdk = nativeOpenSslInputs(paths.opensslSdk, "linux"), receipt = readBuildJson(sdk.receipt),
      descriptor = readBuildJson(paths.opensslTools);
    if (![ 2, 4 ].includes(descriptor?.jobs) || !isDeepStrictEqual(descriptor, { ...config, jobs: descriptor.jobs }) ||
        sdk.receipt !== path.join(paths.opensslSdk, "result.json") || receipt.archive?.path !== archive ||
        receipt.archive.sha256 !== opensslPin.sha256 || receipt.config?.sha256 !== fileHash(paths.opensslTools) ||
        !isDeepStrictEqual(receipt.tools, toolFingerprints(tools.openssl)) || fileHash(archive) !== opensslPin.sha256 ||
        sdk.libraries.length !== 2 || sdk.libraries.some(file => !fs.statSync(file).isFile())) {
      throw new Error("Static OpenSSL SDK does not bind this run's pinned archive, descriptor and tools");
    }
    return sdk;
  }
  return { config, auditIo, auditOpenSsl,
    io: { script: "scripts/build-native-io.js", args: [ libuv, zlib, paths.ioSdk, tools.cmake, tools.openssl.cc,
      tools.ninja, String(jobs) ]},
    openssl: { script: "scripts/build-native-openssl.js", args: [ archive, paths.opensslSdk, paths.opensslTools ]}};
}

/** Fetch (networked, from the pinned mirror release) and build the static libdrm SDK, or admit an existing one.
 * @param {{libdrmSource: string, libdrmSdk: string}} state @param {NodeJS.ProcessEnv} env */
function buildLibdrmSdk(state, env) {
  if (!fs.existsSync(state.libdrmSource)) {
    runNode("scripts/fetch-native-sdk-sources.js", [ "libdrm", state.libdrmSource, "--allow-network" ], env,
      10 * 60 * 1000);
  }
  runNode("scripts/fetch-native-sdk-sources.js", [ "verify-libdrm", state.libdrmSource ], env, 2 * 60 * 1000);
  if (!fs.existsSync(state.libdrmSdk)) {
    runNode("scripts/build-native-libdrm.js", [ path.join(state.libdrmSource, libdrmPin.fileName), state.libdrmSdk,
      canonicalExecutable(linuxLlvmTools.cc), canonicalExecutable("/usr/bin/meson"),
      canonicalExecutable("/usr/bin/ninja"), canonicalExecutable("/usr/bin/tar") ], env, 20 * 60 * 1000);
  }
  return nativeLibdrmInputs(state.libdrmSdk);
}

module.exports = { linuxCmakeTools, linuxHostCompilers, buildLibdrmSdk, assertHermesSdkFingerprints, auditHermesSdk,
  auditOpenmpSdk, auditZstdSdk, hermesBuildCommand, hermesBuildTools,
  ioBuildTools, ioOpenSslRecipe, linuxZstdTools, openmpRecipe, openmpBuildTools, zstdRecipe };
