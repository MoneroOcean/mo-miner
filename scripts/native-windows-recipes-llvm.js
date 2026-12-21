"use strict";

// Descriptor assembly and tool admission are independent of workspace and transport policy.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util"),
  {
    canonicalBuildFile, fileHash, hasExactBuildFields: exact, isSha256, readBuildBytes, sha256Text,
  } = require("./build-source-inputs"),
  { windowsHostSdkInputs } = require("./native-windows-host-sdk-inputs"),
  handoffs = require("./native-windows-controller-handoff"),
  { safeRelative, defaultWindowsNativeLibraryPolicy } = require("./prepare-native-windows-sdk"),
  { isStaticArchive } = require("./native-audit"), catalog = require("../runtime/windows-intel-runtime.json");

const intelRoot = "/opt/intel/oneapi/compiler/2026.2";

/** @param {string} root */
function windowsHostSdkPins(root) {
  const hash = (/** @type {string} */ name) => {
    const file = path.join(root, name + ".json");
    const stat = canonicalBuildFile(file, "Windows host-SDK metadata", 8 << 20);
    return sha256Text(readBuildBytes(file, 8 << 20, stat));
  };
  return { resultSha256: hash("result"), descriptorSha256: hash("sdk"), filesSha256: hash("files"),
    overlaySha256: hash("vfs-overlay") };
}

/** @param {ReturnType<typeof windowsHostSdkPins>} pins */
function validHostSdkPins(pins) {
  return exact(pins, [ "resultSha256", "descriptorSha256", "filesSha256", "overlaySha256" ]) &&
    Object.values(pins).every(isSha256);
}

/** Local LLVM supplies the admitted snapshot hashes. CI hashes the restored thin tools.
 * @param {string} root @param {{lldLink:string,llvmNm:string}} tools @param {typeof fileHash} [hash]
 * @param {{lldLink:string,llvmNm:string}} [snapshot] */
function llvmTools(root, tools, hash = fileHash, snapshot) {
  const clangCl = path.join(root, "bin/icx-cl");
  return { clangCl: { path: clangCl, sha256: hash(clangCl) },
    lldLink: { path: tools.lldLink, sha256: snapshot?.lldLink ?? hash(tools.lldLink), linkTarget: "lld" },
    llvmNm: { path: tools.llvmNm, sha256: snapshot?.llvmNm ?? hash(tools.llvmNm) },
    clangResourceInclude: path.join(root, "lib/clang/23/include") };
}

/** Property order binds the original and recomposed LLVM state byte for byte.
 * @param {string} windowsSdkRoot @param {ReturnType<typeof windowsHostSdkPins>} windowsSdkPins
 * @param {string} hermesRoot @param {string} handoffSha256
 * @param {Parameters<typeof llvmTools>[1]} tools @param {typeof fileHash} [hash] */
function llvmDescriptorInput(windowsSdkRoot, windowsSdkPins, hermesRoot, handoffSha256, tools, hash) {
  const hermesExpectation = /** @type {const} */ ({ kind: "hermes", handoffSha256 });
  return { windowsSdkRoot, windowsSdkPins, hermesRoot, hermesExpectation, tools: llvmTools(intelRoot, tools, hash) };
}

/** Validate the explicit link-order policy before opening any of its input paths.
 * @param {unknown} value @returns {{msvcLibraries:string[],ucrtLibraries:string[],importLibraries:string[]}} */
function validateWindowsLlvmLibraryPolicy(value) {
  const groups = [ "msvcLibraries", "ucrtLibraries", "importLibraries" ];
  if (!exact(value, groups)) { throw new Error("Windows LLVM library policy must name all ordered library groups"); }
  const seen = new Set(), policy = /** @type {Record<string,unknown>} */ (value),
    result = /** @type {Record<string,string[]>} */ ({});
  for (const group of groups) {
    const names = policy[group];
    if (!Array.isArray(names) || names.length < 1 || names.length > 256) {
      throw new Error("Windows LLVM library policy group is empty or excessive: " + group);
    }
    result[group] = names.map(name => {
      if (typeof name !== "string" || !/^[A-Za-z0-9_.+-]{1,128}\.lib$/i.test(name) ||
          safeRelative(name) !== name || name.includes("/") || seen.has(name.toLowerCase())) {
        throw new Error("Windows LLVM library policy contains an unsafe or duplicate basename");
      }
      seen.add(name.toLowerCase()); return name;
    });
  }
  return /** @type {{msvcLibraries:string[],ucrtLibraries:string[],importLibraries:string[]}} */ (result);
}

/** Hash-pin a regular Linux tool file; permit only the explicitly declared sibling alias.
 * @param {ToolPin} pin @param {string} label */
function auditTool(pin, label) {
  const keys = pin && Object.hasOwn(pin, "linkTarget") ? [ "path", "sha256", "linkTarget" ] : [ "path", "sha256" ];
  if (!exact(pin, keys) || !path.isAbsolute(pin.path) || /[\r\n\0]/.test(pin.path) || !isSha256(pin.sha256)) {
    throw new Error("Windows LLVM tool pin is malformed: " + label);
  }
  const stat = fs.lstatSync(pin.path); let file = pin.path;
  if (stat.isSymbolicLink()) {
    const { linkTarget } = pin;
    if (typeof linkTarget !== "string" || !/^[A-Za-z0-9_.+-]{1,128}$/.test(linkTarget) ||
        fs.readlinkSync(pin.path) !== linkTarget) {
      throw new Error("Windows LLVM tool alias differs from its pin: " + label);
    }
    file = path.join(path.dirname(pin.path), linkTarget);
  } else if (Object.hasOwn(pin, "linkTarget")) { throw new Error("Windows LLVM tool pin missing alias: " + label); }
  const target = fs.lstatSync(file);
  if (!target.isFile() || target.nlink !== 1 || fs.realpathSync(file) !== path.resolve(file) ||
      target.size < 1 || target.size > (512 << 20) || fileHash(file) !== pin.sha256) {
    throw new Error("Windows LLVM tool bytes or canonical path differ from their pin: " + label);
  }
  return { path: pin.path, resolvedPath: file, bytes: target.size, sha256: pin.sha256,
    ...(Object.hasOwn(pin, "linkTarget") ? { linkTarget: pin.linkTarget } : {}) };
}

/** Map one ordered basename list to exactly one selected, manifest-bound SDK archive per name.
 * @param {string[]} names @param {string[]} roots @param {Map<string,any>} files
 * @param {string} sdkRoot @param {string} label */
function mapLibraries(names, roots, files, sdkRoot, label) {
  return names.map(name => {
    const found = roots.map(root => files.get((root + "/" + name).normalize("NFC").toLowerCase())).filter(Boolean);
    if (found.length !== 1) {
      throw new Error("Windows LLVM " + label + " library must resolve to exactly one source file: " + name);
    }
    const row = found[0], file = path.join(sdkRoot, row.path), stat = fs.lstatSync(file);
    if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1 || fs.realpathSync(file) !== file ||
        stat.size !== row.bytes || fileHash(file) !== row.sha256 || !isStaticArchive(file)) {
      throw new Error("Windows LLVM selected " + label + " archive changed or is not regular: " + name);
    }
    return { path: file, manifestPath: row.path, bytes: stat.size, sha256: row.sha256,
      origins: row.origins.map((/** @type {any} */ origin) =>
        ({ package: origin.package, packageSha256: origin.packageSha256, member: origin.member })) };
  });
}

/** @typedef {{path:string,sha256:string,linkTarget?:string}} ToolPin */
/** @typedef {{windowsSdkRoot:string,windowsSdkPins:ReturnType<typeof windowsHostSdkPins>,hermesRoot:string,
 * hermesExpectation:{kind:"hermes",handoffSha256:string},
 * libraryPolicy?:ReturnType<typeof validateWindowsLlvmLibraryPolicy>,
 * tools:{clangCl:ToolPin,lldLink:ToolPin,llvmNm:ToolPin,clangResourceInclude:string}}} DescriptorInput */
/** Compose only the maintained Windows LLVM descriptor from pinned inputs. @param {DescriptorInput} input */
function composeWindowsLlvmSdkDescriptor(input) { return composeWindowsLlvmDescriptor(input, []); }

/** Local builds retain the same SDK/tool/runtime admission without inventing CI provenance.
 * @param {Omit<DescriptorInput,"hermesExpectation"> &
 * {hermesExpectation:{kind:"hermes",localBuildId:string,handoffSha256:string}}} input */
function composeLocalWindowsLlvmSdkDescriptor(input) { return composeWindowsLlvmDescriptor(input, [ "localBuildId" ]); }

/** Only the transport entrypoint differs; the descriptor and source policy stay shared.
 * @param {DescriptorInput | Parameters<typeof composeLocalWindowsLlvmSdkDescriptor>[0]} input
 * @param {string[]} identityKeys */
function composeWindowsLlvmDescriptor(input, identityKeys) {
  const toolKeys = [ "clangCl", "lldLink", "llvmNm", "clangResourceInclude" ],
    { libraryPolicy = defaultWindowsNativeLibraryPolicy() } = input || {},
    policy = validateWindowsLlvmLibraryPolicy(libraryPolicy);
  if (!input || !path.isAbsolute(input.windowsSdkRoot) || /[\r\n\0]/.test(input.windowsSdkRoot) ||
      !validHostSdkPins(input.windowsSdkPins) ||
      !exact(input.hermesExpectation, [ "kind", ...identityKeys, "handoffSha256" ]) ||
      input.hermesExpectation.kind !== "hermes" ||
      !exact(input.tools, toolKeys) || typeof input.tools.clangResourceInclude !== "string" ||
      !path.isAbsolute(input.tools.clangResourceInclude) || /[\r\n\0]/.test(input.tools.clangResourceInclude)) {
    throw new Error("Windows LLVM descriptor composition requires explicit source pins and tool paths");
  }
  const hermes = "localBuildId" in input.hermesExpectation ?
    handoffs.windowsLocalControllerHandoffInputs(input.hermesRoot, input.hermesExpectation) :
    handoffs.windowsControllerHandoffInputs(input.hermesRoot, input.hermesExpectation);
  if (hermes.kind !== "hermes") { throw new Error("Windows LLVM descriptor requires a Hermes handoff"); }
  const { intelRuntime } = hermes;
  if (!intelRuntime) { throw new Error("Windows LLVM descriptor requires Intel runtime inputs in the Hermes handoff"); }
  const { root, sdkRoot, sdk, files, actualTree } = windowsHostSdkInputs(input.windowsSdkRoot, input.windowsSdkPins);

  const toolProof = { clangCl: auditTool(input.tools.clangCl, "clangCl"),
      lldLink: auditTool(input.tools.lldLink, "lldLink"), llvmNm: auditTool(input.tools.llvmNm, "llvmNm") },
    resource = input.tools.clangResourceInclude, resourceStat = fs.lstatSync(resource);
  if (!resourceStat.isDirectory() || fs.realpathSync(resource) !== path.resolve(resource)) {
    throw new Error("Windows LLVM Clang resource include directory is not canonical");
  }
  const compilerRoot = path.resolve(path.dirname(input.tools.clangCl.path), ".."),
    relativeResource = path.relative(compilerRoot, resource);
  if (path.isAbsolute(relativeResource) || relativeResource === ".." || relativeResource.startsWith(".." + path.sep)) {
    throw new Error("Windows LLVM resource headers are outside the pinned compiler root");
  }
  const runtimeByName = new Map(catalog.libraries.map(row => [ row.name.toLowerCase(), row ])),
    runtimeMap = intelRuntime.libraries;
  if (!isDeepStrictEqual(Object.keys(runtimeMap).sort(), catalog.libraries.map(row => row.name).sort())) {
    throw new Error("Windows Hermes handoff Intel library set differs from its shared pin catalog");
  }
  const msvcLibraries = policy.msvcLibraries.map(name => {
    const pin = runtimeByName.get(name.toLowerCase());
    if (!pin) {
      const row = mapLibraries([ name ], [ "msvc/lib" ], files, sdkRoot, "MSVC")[0];
      if (!row) { throw new Error("Windows LLVM MSVC library is absent: " + name); } return row;
    }
    const file = runtimeMap[pin.name], expectedPath = path.resolve(input.hermesRoot, "intel-runtime/lib", pin.name);
    if (!file) { throw new Error("Windows Intel runtime archive is absent from its handoff: " + pin.name); }
    const stat = fs.lstatSync(file);
    if (file !== expectedPath || !stat.isFile() || stat.nlink !== 1 || fs.realpathSync(file) !== file ||
        stat.size !== pin.bytes || fileHash(file) !== pin.sha256 || !isStaticArchive(file)) {
      throw new Error("Windows Intel runtime archive differs from the admitted Hermes handoff: " + pin.name);
    }
    return { path: file, manifestPath: "intel-runtime/lib/" + pin.name, bytes: stat.size, sha256: pin.sha256,
      origin: { handoffSha256: hermes.handoffSha256, catalog: "runtime/windows-intel-runtime.json" }};
  });
  if (catalog.libraries.some(row => !policy.msvcLibraries.some(lib => lib.toLowerCase() === row.name.toLowerCase()))) {
    throw new Error("Windows LLVM MSVC policy omits a pinned Intel runtime library");
  }
  const ucrtLibraries = mapLibraries(policy.ucrtLibraries, [ "msvc/lib", "sdk/lib/ucrt" ], files, sdkRoot, "UCRT"),
    importLibraries = mapLibraries(policy.importLibraries, [ "sdk/lib/um" ], files, sdkRoot, "Windows import"),
    intelLibraryRoot = intelRuntime.libRoot,
    expectedRoots = [ "sdk/lib/ucrt", "sdk/lib/um", "msvc/lib" ].map(name => path.join(sdkRoot, name));
  if (!isDeepStrictEqual(sdk.libraryRoots, expectedRoots) || expectedRoots.some(dir =>
    !path.isAbsolute(dir) || !fs.lstatSync(dir).isDirectory() || fs.realpathSync(dir) !== dir ||
    dir.toLowerCase() === intelLibraryRoot.toLowerCase())) {
    throw new Error("Windows host-SDK library roots are redirected, incomplete or collide with Intel runtime");
  }
  const descriptor = { version: 1, tools: llvmToolPaths(input.tools),
    windowsSdk: { sourceRoot: sdk.sourceRoot, overlay: sdk.overlay,
      includeRoots: sdk.includeRoots, libraryRoots: [ ...sdk.libraryRoots, intelLibraryRoot ],
      msvcLibraries: msvcLibraries.map(row => row.path), ucrtLibraries: ucrtLibraries.map(row => row.path),
      importLibraries: importLibraries.map(row => row.path) }};
  require("./build-native-windows-controller").validateWindowsLlvmSdkConfig(descriptor);
  const finalPins = windowsHostSdkPins(root);
  if (!isDeepStrictEqual(finalPins, input.windowsSdkPins)) {
    throw new Error("Windows LLVM descriptor source changed during composition");
  }
  return { descriptor, provenance: { version: 1, role: "windows-llvm21-descriptor-input-map", status: "PASS",
    buildOnly: true, compiled: false, executed: false, publicationQualified: false,
    sourceTrust: { windowsCatalogPublisherAuthenticated: false, windowsChannelCatalogBindingVerified: false },
    windowsSdk: { root, ...finalPins, selectedFileCount: actualTree.files.length, selectedBytes: actualTree.bytes },
    hermes: { root: path.resolve(input.hermesRoot),
      ...("localBuildId" in hermes ? { localBuildId: hermes.localBuildId } : {}), handoffSha256: hermes.handoffSha256,
      intelRuntime: { libraries: catalog.libraries.map(row => ({ name: row.name, path: intelRuntime.libraries[row.name],
        manifestPath: row.path, bytes: row.bytes, sha256: row.sha256 })),
      licenses: catalog.licenses.map(row => ({ path: intelRuntime.licenses[row.path], manifestPath: row.path,
        bytes: row.bytes, sha256: row.sha256 })) }},
    tools: { ...toolProof, clangResourceInclude: resource }, libraryPolicy: policy,
    libraries: { msvcLibraries, ucrtLibraries, importLibraries }}};
}

/** Builder descriptors hold paths. The admissions that selected those paths also hold their hashes.
 * @param {DescriptorInput["tools"]} pins */
function llvmToolPaths(pins) {
  return { clangCl: pins.clangCl.path, lldLink: pins.lldLink.path, llvmNm: pins.llvmNm.path,
    clangResourceInclude: pins.clangResourceInclude };
}

module.exports = { validHostSdkPins, llvmToolPaths, windowsHostSdkPins, intelRoot, llvmTools, llvmDescriptorInput,
  composeWindowsLlvmSdkDescriptor, composeLocalWindowsLlvmSdkDescriptor, validateWindowsLlvmLibraryPolicy,
  auditWindowsLlvmToolFile: auditTool, mapWindowsLlvmSdkLibraries: mapLibraries };
