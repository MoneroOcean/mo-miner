"use strict";

// Transport the verified original Windows runtime closure, not compiler installations or
// test executables. The existing adapter producer owns its library order and constructor roots.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const { buildScopes, existingEntry, runPositionalCli, checkBuild, checkFields, hasExactBuildFields, fileHash,
  readCanonicalBuildJson, readBuildJsonSnapshot, verifySourceInputs, isSha256, hashesMatch, bindInputHashes,
  absolutePath: absolute, isRecord, copyVerifiedFile, hasBuildDirectoryEntries, writeJsonExclusive, regularFile,
  readBuildText, buildFileInputs, boundedInteger, containsBuildPath } = require("./build-source-inputs");
const { pins } = require("./native-dpcpp-pins"), { isStaticArchive } = require("./native-audit"),
  { coffSectionPayloads } = require("./native-compiler-isolation");
const linkKinds = /** @type {const} */ ([ "libraries", "wholeArchives", "objects" ]);
const linkNames = {
  libraries: [ "ur_loader.lib", "ur_common.lib", "cuda.lib", "ur_adapter_level_zero.lib", "level-zero-v2.lib",
    "ur_adapter_opencl.lib", "level_zero_utils.lib", "umf.lib", "umf_ba.lib", "umf_coarse.lib", "umf_utils.lib", "hwloc.lib", "OpenCL.lib" ],
  wholeArchives: [ "mom-sycl-static.lib", "ze_loader.lib" ],
  objects: [ "drivers.obj", "driver-aliases.obj" ],
};
const componentLinks = {
  libraries: linkNames.libraries.map(name => "lib/" + name),
  wholeArchives: linkNames.wholeArchives.map(name => "lib/" + name),
  objects: linkNames.objects.map(name => "objects/" + name),
};

/** @typedef {{libraries: string[], wholeArchives: string[], objects: string[]}} WindowsDpcppLinks */

/** The original producer supplies order; this guard requires exactly the runtime feature
 * boundary and prevents basename collisions, traversal and executable/shared-library payloads.
 * @param {unknown} value @param {boolean} relative @returns {WindowsDpcppLinks} */
function windowsDpcppLinks(value, relative) {
  const r = /** @type {WindowsDpcppLinks} */ (value);
  checkBuild(hasExactBuildFields(r, linkKinds) && linkKinds.every(kind =>
    Array.isArray(r[kind]) && r[kind].length === linkNames[kind].length),
  "Incomplete Windows DPC++ component link closure or invalid membership");
  const valid = relative ? isDeepStrictEqual(r, componentLinks) : linkKinds.every(kind =>
    linkNames[kind].every((name, index) => {
      const file = r[kind][index];
      return absolute(file) && file.endsWith(name) && path.basename(file) === name;
    }));
  const rows = linkKinds.flatMap(kind => r[kind]);
  checkBuild(valid && new Set(rows.map(n => path.basename(n).toLowerCase())).size === rows.length,
    "Invalid Windows DPC++ component membership");
  return r;
}

/** Rehash a bounded installed closure on any build host. Original source/tool paths are provenance, not dependencies
 * after export; this is not authentication of an untrusted SDK. @param {string} root */
function windowsDpcppComponentInputs(root) {
  if (!absolute(root) || fs.realpathSync(root) !== root) { throw new Error("Select a canonical Windows DPC++ component root"); }
  const manifest = path.join(root, "component.json");
  const { value: r, sha256 } = readCanonicalBuildJson(manifest, 1 << 20, "Windows component receipt (regular local file)");
  checkFields(r, { version: 1, kind: "dpcpp-windows", buildOnly: true, publicationQualified: false, pins },
    "Invalid Windows DPC++ component receipt");
  checkBuild(hasExactBuildFields(r, [ "version", "kind", "pins", "link", "files", "producer", "buildOnly", "publicationQualified" ]) &&
    isRecord(r.files) && hasExactBuildFields(r.producer, [ "path", "sha256" ]) && absolute(r.producer.path) &&
    isSha256(r.producer.sha256), "Invalid Windows DPC++ component receipt");
  const link = windowsDpcppLinks(r.link, true), names = linkKinds.flatMap(kind => link[kind]);
  checkBuild(hasExactBuildFields(r.files, names) && hasBuildDirectoryEntries(root, [ "component.json", "lib", "objects" ]),
    "Windows DPC++ component file membership differs");
  const files = /** @type {Record<string, string>} */ ({ [manifest]: sha256 });
  for (const name of names) {
    const file = path.join(root, name), hash = r.files[name];
    const stat = fs.lstatSync(file);
    checkBuild(stat.isFile() && stat.nlink === 1 && fs.realpathSync(file) === file && containsBuildPath(root, file) &&
      isSha256(hash) && fileHash(file) === hash, "Windows DPC++ component bytes/type changed: " + name);
    if (name.startsWith("lib/")) {
      checkBuild(isStaticArchive(file), "Windows DPC++ component needs static archives");
    } else { coffSectionPayloads(file); }
    files[file] = hash;
  }
  for (const directory of [ "lib", "objects" ]) {
    const expected = names.filter(n => n.startsWith(directory + "/")).map(n => path.basename(n));
    checkBuild(hasBuildDirectoryEntries(path.join(root, directory), expected), "Unrecorded Windows DPC++ component file");
  }
  checkBuild(fileHash(manifest) === sha256, "Windows DPC++ component receipt changed during admission");
  const resolve = (/** @type {string[]} */ rows) => rows.map(n => path.join(root, n));
  return { link: { libraries: resolve(link.libraries), wholeArchives: resolve(link.wholeArchives), objects: resolve(link.objects) }, files };
}

/** Consume optional relocatable SDK components without expanding their producer trees. Keep
 * explicit extras first, then the host closure, then the original runtime order. Never
 * deduplicate by basename: independent private LLVM runtimes may legitimately share names.
 * A CUDA image include is selection metadata here; its bytes are admitted by the application reader.
 * @param {WindowsDpcppLinks & {dpcppComponent?: string, hostComponent?: string, nvrtcSdk?: string, cudaImages?: string, includeRoots?: string[], nvmlHeader?: string, hipDriverLibrary?: string}} sdk */
function windowsDpcppSdkInputs(sdk) {
  const optional = [ "cudaImages", "dpcppComponent", "hostComponent", "nvrtcSdk" ].filter(key => Object.hasOwn(sdk || {}, key)),
    baseKeys = [ ...linkKinds, ...optional ], applicationKeys = [ ...baseKeys, "hipDriverLibrary", "includeRoots", "nvmlHeader" ];
  checkBuild(hasExactBuildFields(sdk, baseKeys) || hasExactBuildFields(sdk, applicationKeys),
    "Invalid Windows SDK component selections");
  if (Object.hasOwn(sdk, "dpcppComponent") && !absolute(sdk.dpcppComponent)) { throw new Error("Select an absolute Windows DPC++ component root"); }
  if (Object.hasOwn(sdk, "hostComponent") && !absolute(sdk.hostComponent)) { throw new Error("Select an absolute Windows host component root"); }
  if (Object.hasOwn(sdk, "nvrtcSdk") && !absolute(sdk.nvrtcSdk)) { throw new Error("Select an absolute Windows vendor NVRTC SDK root"); }
  checkBuild(!Object.hasOwn(sdk, "cudaImages") || (absolute(sdk.cudaImages) && path.extname(sdk.cudaImages) === ".inc"),
    "Select an absolute Windows CUDA image include ending in .inc");
  checkBuild(!Object.hasOwn(sdk, "cudaImages") || !Object.hasOwn(sdk, "nvrtcSdk"),
    "Windows CUDA image include and vendor NVRTC SDK selections are mutually exclusive");
  const component = Object.hasOwn(sdk, "dpcppComponent") ? windowsDpcppComponentInputs(/** @type {string} */ (sdk.dpcppComponent)) : null;
  // Load this independent reader lazily: its producer imports SDK planning code that can
  // indirectly depend on this consumer module during startup.
  const host = Object.hasOwn(sdk, "hostComponent") ? require("./native-windows-host-component").windowsHostComponentInputs(/** @type {string} */ (sdk.hostComponent)) : null;
  // The import archive is consumed only by driver discovery, never by the static link.
  // Do not permit a separate SDK path to bypass the host producer's admitted bytes.
  checkBuild(!host || !Object.hasOwn(sdk, "hipDriverLibrary") || sdk.hipDriverLibrary === host.runtimeInputs["amdhip64"],
    "Windows application HIP driver library must match the host component");
  /** @type {Record<string, string>} */ let nvrtcFiles = {};
  if (Object.hasOwn(sdk, "nvrtcSdk")) {
    if (process.platform !== "linux") { throw new Error("Windows vendor NVRTC SDK provenance is Linux-bound; select it from a Linux cross-build host"); }
    const root = /** @type {string} */ (sdk.nvrtcSdk), producer = require("./prepare-native-nvrtc-sdk"),
      admitted = producer.nvrtcSdkInputs("windows", root), receipt = admitted.receipt, plan = producer.memberPlan("windows"),
      libraryRows = plan.filter(row => "source" in row && row.output.startsWith("lib/x64/") && row.output.endsWith(".lib"));
    checkBuild(receipt.output === root && admitted.receiptFile === path.join(root, "sdk.json") && libraryRows.length === 3,
      "Windows vendor NVRTC SDK changed or has an incomplete static library cohort");
    for (const row of libraryRows) {
      const expected = path.join(root, ...row.output.split("/")), matches = sdk.libraries.filter(file => path.basename(file).toLowerCase() === path.basename(expected).toLowerCase());
      if (matches.length !== 1 || matches[0] !== expected) { throw new Error("Windows application must select each admitted vendor NVRTC archive exactly once: " + row.output); }
    }
    nvrtcFiles = admitted.files;
  }
  const link = { libraries: /** @type {string[]} */ ([]), wholeArchives: /** @type {string[]} */ ([]), objects: /** @type {string[]} */ ([]) };
  for (const name of linkKinds) {
    const maximum = name === "objects" ? 64 : 512, suffix = name === "objects" ? /\.(?:o|obj)$/i : /\.(?:a|lib)$/i;
    if (!Array.isArray(sdk[name]) || sdk[name].length > maximum || sdk[name].some(file => !absolute(file) || !suffix.test(file))) { throw new Error("Windows SDK links must be bounded literal static inputs"); }
    link[name] = [ ...sdk[name], ...(name === "libraries" ? host?.link.libraries || [] : []), ...(component?.link[name] || []) ];
    if (link[name].length > maximum) { throw new Error("Merged Windows SDK links exceed bounded input limits"); }
  }
  const files = linkKinds.flatMap(kind => link[kind]);
  if (new Set(files.map(file => file.toLowerCase())).size !== files.length) { throw new Error("Duplicate Windows SDK/component input"); }
  const hashes = /** @type {Record<string, string>} */ ({}), foldedHashes = new Set();
  for (const cohort of [ host?.files, component?.files, nvrtcFiles ]) {
    for (const [ file, hash ] of Object.entries(cohort || {})) {
      if (!absolute(file) || !isSha256(hash)) { throw new Error("Invalid Windows SDK component hash entry: " + file); }
      if (foldedHashes.has(file.toLowerCase())) { throw new Error("Duplicate Windows SDK component receipt/input: " + file); }
      foldedHashes.add(file.toLowerCase());
      hashes[file] = hash;
    }
  }
  return { link, files: hashes };
}

/** Stage only an already-admitted link fragment. Public for bounded structural fixtures;
 * real exports must first use exportWindowsDpcppComponent's original-source admission.
 * @param {WindowsDpcppLinks} selected @param {{path: string, sha256: string}} producer @param {string} output */
function stageWindowsDpcppComponent(selected, producer, output) {
  const links = windowsDpcppLinks(selected, false), originals = linkKinds.flatMap(kind => links[kind]);
  checkBuild(hasExactBuildFields(producer, [ "path", "sha256" ]) && absolute(producer.path) && isSha256(producer.sha256), "Invalid Windows DPC++ component producer");
  checkBuild(absolute(output) && !existingEntry(output) && path.join(fs.realpathSync(path.dirname(output)), path.basename(output)) === output,
    "Windows DPC++ component output must be new and canonical");
  const inputs = /** @type {Record<string, string>} */ ({});
  for (const file of originals) {
    if (!fs.lstatSync(file).isFile() || fs.realpathSync(file) !== file || containsBuildPath(output, file) || containsBuildPath(path.dirname(file), output)) { throw new Error("Windows component overlaps or aliases a producer input"); }
    inputs[file] = fileHash(file);
    if (file.endsWith(".lib")) { if (!isStaticArchive(file)) { throw new Error("Windows component input is not a static archive"); } } else { coffSectionPayloads(file); }
  }
  fs.mkdirSync(output, { mode: 0o700 }); fs.mkdirSync(path.join(output, "lib")); fs.mkdirSync(path.join(output, "objects"));
  const files = /** @type {Record<string, string>} */ ({}), targetNames = linkKinds.flatMap(kind => componentLinks[kind]);
  for (const [ index, file ] of originals.entries()) {
    const name = targetNames[index], expected = inputs[file] || "";
    if (!name) { throw new Error("Incomplete Windows component export plan"); }
    copyVerifiedFile(file, path.join(output, name), expected, "Windows component input");
    files[name] = expected;
  }
  checkBuild(hashesMatch(inputs), "Windows component input changed during export");
  writeJsonExclusive(path.join(output, "component.json"), { version: 1, kind: "dpcpp-windows", pins, link: componentLinks, files, producer, buildOnly: true, publicationQualified: false });
  return windowsDpcppComponentInputs(output);
}

/** Verify the original SDK, adapter isolation and lazy bindings without copying them.
 * Fresh exports and local warm builds share this admission; no producer receipt is restamped.
 * @param {string} producer @param {string} cuda @param {NodeJS.ProcessEnv} environment
 * @param {import("./prepare-native-windows-adapters").WindowsSdkSelection} expected */
function windowsDpcppProducerInputs(producer, cuda, environment, expected) {
  if (process.platform !== "linux" || environment["MOM_AOT_BUILD_ONLY"] !== "1" || ![ producer, cuda ].every(absolute)) { throw new Error("Windows component export requires Linux, explicit roots and MOM_AOT_BUILD_ONLY=1"); }
  const { value: r, sha256: producerSha } = readCanonicalBuildJson(producer, 8 << 20, "Windows adapter producer receipt");
  checkFields(r, { version: 1, ...buildScopes.buildOnly }, "Invalid Windows adapter producer receipt");
  checkBuild(hasExactBuildFields(r, [ "version", "sdkFile", "descriptorFile", "inputs", "recipe", "adapters", "headers",
    "driver", "link", "binding", "runtimeBinding", "buildOnly", "executed", "publicationQualified", "scope" ]) &&
    typeof r.scope === "string" && r.scope && isRecord(r.inputs) && isRecord(r.headers) && Object.keys(r.headers).length &&
    hasExactBuildFields(r.driver, [ "objects", "names", "pointers", "aliases" ]),
  "Invalid Windows adapter producer receipt");
  const { adapterSdkInputs, windowsRuntimeLinks, windowsAdapterRecipe, windowsDriverRequirements,
    windowsBindingProbe, windowsAdapterHeaders } = require("./prepare-native-windows-adapters");
  verifySourceInputs(r.recipe, windowsAdapterRecipe(), "Windows adapter export recipe");
  const before = adapterSdkInputs(r.sdkFile, r.descriptorFile, cuda, expected), output = path.dirname(producer),
    links = windowsDpcppLinks(windowsRuntimeLinks(before.sdk.artifacts, r.adapters, r.driver.objects), false);
  checkBuild(isDeepStrictEqual(r.inputs, before.inputs) && isDeepStrictEqual(links, r.link) &&
    isDeepStrictEqual(links.objects, linkNames.objects.map(name => path.join(output, name))) &&
    isDeepStrictEqual(r.headers, windowsAdapterHeaders(output, before.config.windowsSdk.overlay, Date.now())),
  "Windows component differs from its producer inputs or link selection");
  /** @type {[string, string][]} */
  const entries = [
    [ producer, producerSha ], [ before.beforeFile, before.beforeSha256 ],
    ...Object.entries(before.sdk.fingerprints), ...Object.entries(r.inputs), ...Object.entries(r.headers),
    [ before.sdk.binding.path, before.sdk.binding.sha256 ],
    ...before.sdk.artifacts.map((/** @type {{path: string, sha256: string}} */ row) => /** @type {[string, string]} */ ([ row.path, row.sha256 ])),
  ];
  for (const row of r.driver.objects) {
    checkBuild(hasExactBuildFields(row, [ "path", "sha256" ]), "Invalid Windows driver object");
    entries.push([ regularFile(row.path, "Windows driver object", true), row.sha256 ]);
  }
  const log = (/** @type {string} */ name) => readBuildText(regularFile(path.join(output, name + ".log"), "Windows driver metadata", true), 16 << 20);
  const { names, pointers } = windowsDriverRequirements(log("driver-imports")),
    aliases = windowsTypedDriverAliases(log("driver-symbols"), names, "cuda");
  checkBuild(names.length >= 20 && names.length <= 512 && names.includes("cuInit") && names.includes("nvmlErrorString") &&
    isDeepStrictEqual({ objects: r.driver.objects, names, pointers, aliases }, r.driver),
  "Invalid Windows driver binding inputs");
  const toolHashes = buildFileInputs(Object.values(before.tools)),
    sourceHashes = buildFileInputs([ require.resolve("./native-compiler-isolation"), require.resolve("./build-source-inputs") ]);
  for (const row of r.adapters) {
    const directory = path.join(output, row.kind + "-isolated"), input = path.join(output, row.kind + ".lib");
    checkBuild(hasExactBuildFields(row, [ "kind", "factory", "isolation", "isolationSha256", "archive", "sha256" ]) &&
      row.isolation === path.join(directory, "result.json") && row.archive === path.join(directory, row.kind + ".lib"),
    "Invalid Windows adapter producer paths");
    const { value: isolated, sha256: isolationSha256 } = readCanonicalBuildJson(row.isolation, 8 << 20, "Windows adapter isolation");
    const transformed = isolated?.transformed?.[0], checks = [ "memberOrderPreserved", "nonDirectivePayloadsPreserved",
      "mappedDirectivesPreserved", "symbolOrderPreserved", "auxiliaryRecordsPreserved", "relocationsPreserved" ];
    checkBuild(isolationSha256 === row.isolationSha256 && hasExactBuildFields(isolated, [ "version", "prefix", "entryPoints", "symbols", "map",
      "mapSha256", "transformed", "toolHashes", "sourceHashes", "checks", "buildOnly", "executed", "publicationQualified" ]) &&
      isolated.version === 1 && isolated.buildOnly === true && boundedInteger(isolated.symbols, 1, 1000000) &&
      isolated.executed === false && isolated.publicationQualified === false && isolated.map === path.join(directory, "rename.map") &&
      isDeepStrictEqual(isolated.toolHashes, toolHashes) && isDeepStrictEqual(isolated.sourceHashes, sourceHashes) &&
      isolated.prefix === "mom_ur_" + row.kind.replaceAll("-", "_") + "_private_" && isDeepStrictEqual(isolated.entryPoints, [ row.factory ]) &&
      Array.isArray(isolated.transformed) && isolated.transformed.length === 1 &&
      hasExactBuildFields(transformed, [ "input", "inputSha256", "output", "sha256", "rewrittenMembers", "members", "checkedMemberSha256" ]) &&
      transformed.input === input && transformed.output === row.archive && transformed.sha256 === row.sha256 &&
      isSha256(transformed.checkedMemberSha256) && boundedInteger(transformed.members, 1, Number.MAX_SAFE_INTEGER) &&
      boundedInteger(transformed.rewrittenMembers, 0, transformed.members) &&
      hasExactBuildFields(isolated.checks, checks) && !checks.some(n => isolated.checks[n] !== true),
    "Windows adapter isolation preservation differs");
    entries.push([ row.isolation, isolationSha256 ], [ regularFile(row.archive, "Windows isolated adapter", true), row.sha256 ],
      [ regularFile(input, "Windows merged adapter", true), transformed.inputSha256 ],
      [ regularFile(isolated.map, "Windows isolation map", true), isolated.mapSha256 ]);
  }
  for (const runtime of [ false, true ]) {
    const { proof, files } = windowsBindingProbe(before.config, output, links, runtime);
    checkBuild(isDeepStrictEqual(runtime ? r.runtimeBinding : r.binding, proof), "Invalid Windows adapter binding proof");
    entries.push(...Object.entries(files));
  }
  const bound = bindInputHashes(entries, "Invalid or conflicting Windows component input: ",
    "Windows component provenance changed: ", absolute);
  return { links, producer: { path: producer, sha256: producerSha }, files: bound };
}

/** Join the installed closure to its admitted original producer, not just its self-authored hashes.
 * This also preserves archive order and rejects an otherwise-valid component from another build.
 * @param {string} output @param {ReturnType<typeof windowsDpcppProducerInputs>} original */
function matchWindowsDpcppComponent(output, original) {
  const result = windowsDpcppComponentInputs(output), receipt = path.join(output, "component.json"),
    { value: manifest } = readBuildJsonSnapshot(receipt, 1 << 20, { sha256: result.files[receipt] || "",
      message: "Windows component receipt changed during admission" });
  if (!isDeepStrictEqual(manifest.producer, original.producer)) { throw new Error("Windows component belongs to another original producer"); }
  for (const kind of linkKinds) {
    const selected = original.links[kind], installed = result.link[kind];
    if (selected.length !== installed.length || selected.some((file, index) => {
      const target = installed[index];
      return !target || path.basename(file) !== path.basename(target) || original.files[file] !== result.files[target];
    })) { throw new Error("Windows component differs from its original ordered payloads"); }
  }
  checkBuild(hashesMatch(original.files), "Windows component provenance changed during admission");
  return result;
}

/** Export a fresh component only after full source admission; warm users call the same matcher.
 * @param {string} producer @param {string} cuda @param {string} output @param {NodeJS.ProcessEnv} environment
 * @param {import("./prepare-native-windows-adapters").WindowsSdkSelection} expected */
function exportWindowsDpcppComponent(producer, cuda, output, environment, expected) {
  if (!absolute(output)) { throw new Error("Windows component output must be absolute"); }
  const original = windowsDpcppProducerInputs(producer, cuda, environment, expected);
  stageWindowsDpcppComponent(original.links, original.producer, output);
  return matchWindowsDpcppComponent(output, original);
}

/** One SDK-typed binding generator for all installed Windows GPU drivers. Own the linker
 * labels explicitly instead of decoding a compiler's private C++ name-mangling grammar.
 * The asm annotation names a symbol; it contains no assembly instructions or API prototypes.
 * @param {string[]} names @param {"hip" | "cuda"} kind */
function windowsDriverBindings(names, kind) {
  validateDriverNames(names, kind);
  const family = kind === "hip" ? "Hip" : "Cuda", prefix = "mom_" + kind;
  return [ ...(kind === "hip" ? [ "#define __HIP_DISABLE_CPP_FUNCTIONS__" ] : []),
    '#include "runtime/windows-' + kind + '-driver.h"', ...names.flatMap((name, index) => {
      const key = prefix + "_name_" + index, thunk = "Mom" + family + "Thunk" + index;
      return [ `inline constexpr char ${key}[] = ${JSON.stringify(name)};`,
        `template<class> struct ${thunk};`,
        `template<class R, class... A> struct ${thunk}<R(*)(A...)> { static R call(A... args) asm("${prefix}_thunk_${index}"); };`,
        `template<class R, class... A> R ${thunk}<R(*)(A...)>::call(A... args) {`,
        `  return mom::runtime::Windows${family}Call<decltype(&::${name})>::template call<${key}>(args...);`,
        "}",
        `extern "C" { decltype(&::${name}) __imp_${name} = &${thunk}<decltype(&::${name})>::call; }` ];
    }), "" ].join("\n");
}

/** Metadata becomes source/linker text, so admit only unique bounded public driver names.
 * @param {string[]} names @param {"hip" | "cuda"} kind */
function validateDriverNames(names, kind) {
  if (![ "hip", "cuda" ].includes(kind) || !Array.isArray(names) || !names.length || names.length > 1024 ||
      new Set(names).size !== names.length || names.some(name => typeof name !== "string" ||
        !(kind === "hip" ? /^hip[A-Za-z0-9_]{1,127}$/ : /^(?:cu|nvml)[A-Z]\w{0,126}$/).test(name))) {
    throw new Error("Invalid Windows driver binding names");
  }
}

/** Generate typed static import bindings from the linker's actual HIP driver requirements.
 * No API prototype list, driver path or calling convention is duplicated here: the official
 * SDK supplies each signature, and the runtime fixes System32-only lookup. This metadata is a
 * trusted build input, never pool/miner configuration. @param {string} text */
function windowsHipBindings(text) {
  if (typeof text !== "string" || Buffer.byteLength(text) > (4 << 20) || /\bDelayImport\s*\{/.test(text)) { throw new Error("Invalid Windows HIP import metadata"); }
  const blocks = [ ...text.matchAll(/^Import \{\r?\n\s*Name:\s*([^\s]+)\r?\n([\s\S]*?)^\}/gm) ].filter(match => match[1]?.toLowerCase() === "amdhip64_7.dll");
  if (blocks.length !== 1) { throw new Error("Expected exactly one installed AMD HIP driver import"); }
  /** @type {string[]} */
  const names = [];
  for (const line of (blocks[0]?.[2] || "").split(/\r?\n/).map(line => line.trim()).filter(Boolean)) {
    if (/^Import(?:LookupTable|AddressTable)RVA: 0x[0-9a-f]+$/i.test(line)) { continue; }
    const name = line.match(/^Symbol: (hip[A-Za-z0-9_]{1,127}) \(\d+\)$/)?.[1];
    if (!name || names.length >= 1024 || names.includes(name)) { throw new Error("Unsupported Windows HIP import symbol"); }
    names.push(name);
  }
  if (!names.includes("hipGetDeviceCount")) { throw new Error("Windows HIP bindings must retain device discovery"); }
  return { names, source: windowsDriverBindings(names, "hip") };
}

/** Some SDK objects call the C function directly; others use its __imp_ pointer. Bind both
 * to the same compiler-generated typed thunk, without hand-written API prototypes or assembly.
 * The recorded llvm-nm output must contain our exact generated linker labels.
 * @param {string} text @param {string[]} names */
function windowsHipAliases(text, names) { return windowsTypedDriverAliases(text, names, "hip"); }

/** Share the same compiler-typed thunk/weak-alias mechanism for installed Windows drivers.
 * @param {string} text @param {string[]} names @param {"hip" | "cuda"} kind */
function windowsTypedDriverAliases(text, names, kind) {
  validateDriverNames(names, kind);
  const label = kind.toUpperCase(), prefix = "mom_" + kind + "_thunk_";
  if (typeof text !== "string" || Buffer.byteLength(text) > (4 << 20)) { throw new Error("Invalid typed " + label + " alias inputs"); }
  const functions = text.split(/\r?\n/).map(line => line.match(/^(\S+) T(?:\s|$)/)?.[1]).filter(name => name?.startsWith(prefix));
  if (functions.length !== names.length) { throw new Error("Typed " + label + " thunk count mismatch"); }
  return names.map((name, index) => {
    const symbol = prefix + index;
    if (functions.filter(value => value === symbol).length !== 1) { throw new Error("Unresolved official-SDK " + label + " thunk"); }
    return "/alternatename:" + name + "=" + symbol;
  });
}

module.exports = { windowsDriverBindings, windowsHipBindings, windowsHipAliases, windowsTypedDriverAliases,
  windowsDpcppLinks, windowsDpcppComponentInputs, windowsDpcppSdkInputs, stageWindowsDpcppComponent,
  windowsDpcppProducerInputs, matchWindowsDpcppComponent, exportWindowsDpcppComponent };
runPositionalCli(require.main === module, 4, "Usage: native-windows-dpcpp-component.js /adapters/result.json /CUDA /new/component SDK-selection-JSON",
  null,
  (producer, cuda, output, selection) => {
    const result = exportWindowsDpcppComponent(producer, cuda, output, process.env, JSON.parse(selection));
    console.log(JSON.stringify(result.link, null, 2));
  });
