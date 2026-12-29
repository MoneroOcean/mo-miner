"use strict";

// Install only the original runtime/link closure, not compiler tools, test executables or
// build trees. The actual Ninja link edge owns archive membership; no second library list.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"), { isDeepStrictEqual } = require("node:util");
const { existingEntry, runPositionalCli, checkBuild, fileHash, readCanonicalBuildJson, isSha256, absolutePath: absolute,
  relativeMember, isRecord, hasExactBuildFields, hasBuildDirectoryEntries, regularFile, buildPathsOverlap,
  copyVerifiedFile, writeJsonExclusive } = require("./build-source-inputs");
const { pins } = require("./native-dpcpp-pins");
const { verifyLinuxSysrootRecord } = require("./native-linux-sysroot"), { isStaticArchive } = require("./native-audit"),
  { nativeSdkEnvironment } = require("./build-environment");
const adapters = { "cuda-adapter.o": "cuda-native/adapter.o", "level-zero-v2-adapter.o": "level-zero-v2-native/adapter.o" };
const requiredLibraries = [ "libmom-sycl-static.a", "libur_loader.a", "libur_adapter_level_zero.a", "libur_adapter_opencl.a", "libOpenCL.a", "libze_loader.a", "libhwloc.a" ];

/** Read Ninja's dependency graph, not its shell commands. Ignore order-only build targets;
 * only real link inputs can become SDK payloads. The two fixture objects are not SDK code.
 * @param {string} text @param {string} build */
function dpcppRuntimeGraph(text, build) {
  if (typeof text !== "string" || Buffer.byteLength(text) > (64 << 10) || !absolute(build)) { throw new Error("Invalid bounded DPC++ link graph"); }
  const lines = text.trimEnd().split(/\r?\n/), archives = [], objects = new Set(Object.values(adapters)),
    fixtures = new Set([ "native-dpcpp-static.cpp.o", "driver-library.cpp.o" ]);
  if (lines.shift() !== "native-dpcpp-core:" || !/^ {2}input: CXX_EXECUTABLE_LINKER__native-dpcpp-core_Release$/.test(lines.shift() || "")) { throw new Error("Unrecognized DPC++ SDK link edge"); }
  let outputs = false;
  for (const line of lines) {
    if (line === "  outputs:") { if (outputs) { throw new Error("Duplicate DPC++ graph outputs"); } outputs = true; continue; }
    if (outputs) { if (line !== "    all") { throw new Error("Unexpected DPC++ graph output"); } continue; }
    if (/^ {4}\|\| [^\r\n\0]+$/.test(line)) { continue; }
    const implicit = line.match(/^ {4}\| (.+)$/), input = implicit?.[1] || line.match(/^ {4}(.+)$/)?.[1];
    if (!relativeMember(input, 4096) || !absolute(path.join(build, input))) { throw new Error("Invalid DPC++ graph input"); }
    if (!implicit && /^CMakeFiles\/native-dpcpp-core\.dir\/.+\//.test(input) && fixtures.delete(path.basename(input))) { continue; }
    if (implicit && /^[A-Za-z0-9_./-]+\.a$/.test(input)) { archives.push(input); continue; }
    if (!implicit || !objects.delete(input)) { throw new Error("Unrecognized or duplicate DPC++ runtime object"); }
  }
  const names = archives.map(n => path.basename(n));
  checkBuild(outputs && !fixtures.size && !objects.size && archives.length <= 32 && new Set(names).size === names.length &&
    archives.includes("libmom-sycl-static.a") && !requiredLibraries.some(n => !names.includes(n)),
  "Incomplete DPC++ runtime graph");
  return { archives: archives.map(n => path.join(build, n)),
    objects: Object.fromEntries(Object.entries(adapters).map(([ name, file ]) => [ name, path.join(build, file) ])) };
}

/** Reconstruct the same ordered installation plan on export and admission. Parsing the
 * recorded graph after relocation does not require the original SDK to be present.
 * @param {string} text @param {string} build */
function runtimePayloads(text, build) {
  const graph = dpcppRuntimeGraph(text, build);
  return [ ...graph.archives.map(source => ({ source, name: "lib/" + path.basename(source) })),
    ...Object.entries(graph.objects).map(([ name, source ]) => ({ source, name: "objects/" + name })) ];
}

/** Pin the ordered link edge and each input before publishing the producer receipt.
 * @param {string} ninja @param {string} build @param {NodeJS.ProcessEnv} environment */
function captureRuntimeGraph(ninja, build, environment) {
  const query = spawnSync(ninja, [ "-C", build, "-t", "query", "native-dpcpp-core" ], { env: nativeSdkEnvironment(environment), encoding: "utf8", timeout: 30000, maxBuffer: 64 << 10 });
  if (query.status !== 0 || query.error || query.signal || query.stderr) { throw new Error("DPC++ Ninja link query failed or warned"); }
  const files = /** @type {Record<string, string>} */ ({});
  for (const { source, name } of runtimePayloads(query.stdout, build)) {
    files[name] = fileHash(regularFile(source, "DPC++ runtime input"));
  }
  return { graph: query.stdout, files };
}

/** Namespace-isolated helpers are ordinary x86-64 relocatable objects, never application
 * libraries or executable payloads. @param {string} file */
function dpcppObject(file) {
  const data = Buffer.alloc(20), fd = fs.openSync(file, "r");
  try { return fs.readSync(fd, data, 0, data.length, 0) === data.length && data.subarray(0, 6).toString("hex") === "7f454c460201" && data.readUInt16LE(16) === 1 && data.readUInt16LE(18) === 62; } finally { fs.closeSync(fd); }
}

/** Rehash the installed closure on each build. When auditing an intact producer, also
 * match every installed payload against its original link input. No tools are executed.
 * @param {string} root @param {{path:string, sha256:string}} [original] */
function dpcppComponentInputs(root, original) {
  if (!absolute(root) || fs.realpathSync(root) !== root) { throw new Error("Select a canonical DPC++ component root"); }
  const receipt = path.join(root, "component.json"),
    { value: r, sha256: receiptSha256 } = readCanonicalBuildJson(receipt, 1 << 20, "DPC++ component receipt");
  if (r?.version !== 1 || r.kind !== "dpcpp-linux" || r.buildOnly !== true || r.publicationQualified !== false ||
      !isDeepStrictEqual(r.pins, pins) || !isRecord(r.files) || !absolute(r.producer?.path) || !isSha256(r.producer.sha256) ||
      (original && !isDeepStrictEqual(r.producer, original))) { throw new Error("Invalid complete DPC++ component receipt"); }
  if (original) {
    const producer = readCanonicalBuildJson(original.path, 8 << 20, "DPC++ producer");
    checkBuild(producer.sha256 === original.sha256 && isDeepStrictEqual(producer.value.runtime, { graph: r.graph, files: r.files }),
      "DPC++ runtime graph differs from its producer");
  }
  const payloads = runtimePayloads(r.graph, path.join(path.dirname(r.producer.path), "build")),
    expected = payloads.map(row => row.name), libraries = expected.filter(name => name.startsWith("lib/"));
  if (!isDeepStrictEqual(r.libraries, libraries) || !hasExactBuildFields(r.files, expected) ||
      !hasBuildDirectoryEntries(root, [ "component.json", "lib", "objects" ])) { throw new Error("DPC++ component membership differs"); }
  const files = /** @type {Record<string, string>} */ ({ [receipt]: receiptSha256 });
  for (const { name, source } of payloads) {
    const file = path.join(root, name), hash = r.files[name], stat = fs.lstatSync(file);
    if (!stat.isFile() || stat.nlink !== 1 || fs.realpathSync(file) !== file || !isSha256(hash) || fileHash(file) !== hash ||
        (name.startsWith("lib/") ? !isStaticArchive(file) : !dpcppObject(file))) { throw new Error("DPC++ component bytes/type changed: " + name); }
    checkBuild(!original || fileHash(regularFile(source, "DPC++ runtime input")) === hash,
      "DPC++ component differs from original runtime input: " + name);
    files[file] = hash;
  }
  for (const directory of [ "lib", "objects" ]) {
    const names = expected.filter(n => n.startsWith(directory + "/")).map(n => path.basename(n));
    if (!hasBuildDirectoryEntries(path.join(root, directory), names)) { throw new Error("Unrecorded DPC++ component file"); }
  }
  checkBuild(fileHash(receipt) === receiptSha256 && (!original || fileHash(original.path) === original.sha256),
    "DPC++ component receipt changed during admission");
  const host = path.join(root, "lib/libmom-sycl-static.a");
  return { links: [ "-Wl,--whole-archive", host, "-Wl,--no-whole-archive", ...libraries.filter(n => n !== "lib/libmom-sycl-static.a").map(n => path.join(root, n)),
    "-Wl,-Bstatic", "-lstdc++fs", "-Wl,-Bdynamic" ], sdkObjects: Object.keys(adapters).map(n => ({ object: path.join(root, "objects", n) })), files };
}

/** Export a completed original SDK with the SAME Ninja binary that produced it. Running a
 * mismatched Ninja may rewrite its build log even for a query: reject it before invocation.
 * @param {string} producer @param {string} ninja @param {string} output @param {NodeJS.ProcessEnv} [environment] */
function exportDpcppComponent(producer, ninja, output, environment = process.env) {
  if (process.platform !== "linux" || environment["MOM_AOT_BUILD_ONLY"] !== "1" || ![ producer, ninja, output ].every(absolute)) { throw new Error("DPC++ component export requires Linux, explicit paths and MOM_AOT_BUILD_ONLY=1"); }
  const { value: r, sha256: sourceSha256 } = readCanonicalBuildJson(producer, 8 << 20, "DPC++ producer"),
    root = path.dirname(producer), build = path.join(root, "build");
  if (r?.version !== 1 || r.target !== "linux" || r.buildOnly !== true || r.executed !== false || !isDeepStrictEqual(r.pins, pins) ||
      r.archive !== path.join(build, "libmom-sycl-static.a") || fileHash(r.archive) !== r.sha256 || !r.inputs?.[ninja] || fileHash(ninja) !== r.inputs[ninja]) { throw new Error("DPC++ producer or matching Ninja identity differs"); }
  verifyLinuxSysrootRecord(r.sysroot, "DPC++ static SDK");
  if (existingEntry(output)) { throw new Error("DPC++ component output must be new"); }
  const target = path.join(fs.realpathSync(path.dirname(output)), path.basename(output));
  if (target !== output) { throw new Error("Select a canonical DPC++ component output"); }
  if (buildPathsOverlap(root, target)) { throw new Error("DPC++ component output overlaps its producer"); }
  const runtime = captureRuntimeGraph(ninja, build, environment);
  if (!isDeepStrictEqual(runtime, r.runtime)) { throw new Error("DPC++ runtime graph changed before export"); }
  const payloads = runtimePayloads(runtime.graph, build);
  fs.mkdirSync(output, { mode: 0o700 }); fs.mkdirSync(path.join(output, "lib")); fs.mkdirSync(path.join(output, "objects"));
  const files = /** @type {Record<string, string>} */ ({}), libraries = [];
  for (const { source, name } of payloads) {
    const hash = runtime.files[name];
    if (!hash || (source === r.archive && hash !== r.sha256)) { throw new Error("DPC++ export input differs from producer"); }
    copyVerifiedFile(source, path.join(output, name), hash, "DPC++ export input");
    files[name] = hash; if (name.startsWith("lib/")) { libraries.push(name); }
  }
  if (fileHash(producer) !== sourceSha256 || fileHash(ninja) !== r.inputs[ninja]) { throw new Error("DPC++ export inputs changed"); }
  const original = { path: producer, sha256: sourceSha256 };
  writeJsonExclusive(path.join(output, "component.json"), { version: 1, kind: "dpcpp-linux", pins, libraries, files,
    producer: original, graph: runtime.graph, buildOnly: true, publicationQualified: false });
  return dpcppComponentInputs(output, original);
}

module.exports = { captureRuntimeGraph, dpcppRuntimeGraph, dpcppComponentInputs, exportDpcppComponent };
runPositionalCli(require.main === module, 3, "Usage: native-dpcpp-component.js /producer/result.json /matching/ninja /new/component",
  null, (producer, ninja, output) => {
    const r = exportDpcppComponent(producer, ninja, output);
    console.log("[native-sdk] Exported complete static DPC++ component (" + Object.keys(r.files).length + " bound files); not runtime-qualified.");
  });
