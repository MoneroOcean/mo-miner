"use strict";

const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const { fileHash } = require("../../scripts/build-source-inputs");
const { sealNativePePages } = require("../../scripts/native-pe-audit");
const { assembleNativeNotices } = require("../../scripts/prepare-native-notices");
const linux = require("../../scripts/build-native-release"), windows = require("../../scripts/build-native-windows-controller");
const packer = require("../../scripts/pack-native-executable");
const { editJson, elfExecutable, mkdir, nativePeFixture, setStableMtime, sha256, tempDir,
  transientRewriteRestore, writeFile, writeJson } = require("./fs-fixture");

const candidateFlags = { buildOnly: true, publicationQualified: false };
const binding = file => ({ path: file, sha256: fileHash(file) });
const fileBinding = file => ({ ...binding(file), bytes: fs.statSync(file).size });

const makeSummary = (tests, pass = tests, skipped = 0, failed = 0) =>
  `ℹ tests ${tests}\nℹ suites 1\nℹ pass ${pass}\nℹ fail ${failed}\nℹ cancelled 0\nℹ skipped ${skipped}\n`;

// Verify the race really left only ctime changed, even when the operation rejected as expected.
function assertTransientRewrite(file, run, label = file) {
  setStableMtime(file);
  const hash = fileHash(file), before = fs.statSync(file, { bigint: true });
  run(hash);
  const after = fs.statSync(file, { bigint: true });
  assert.equal(fileHash(file), hash, label + " bytes are restored");
  assert.equal(after.mtimeNs, before.mtimeNs, label + " mtime is restored");
  assert.notEqual(after.ctimeNs, before.ctimeNs, label + " ctime still records the rewrite");
}

function producerBinding(file) {
  const producerReceipt = binding(file);
  return { componentHashes: { [file]: producerReceipt.sha256 }, producerReceipt };
}

/** Only the real PE packing path needs an import table for its loader audit. */
function writeExecutable(output, target, withImport = false) {
  if (target !== "win32") { return writeFile(output, elfExecutable(), 0o755); }
  const pe = nativePeFixture(), data = pe.bytes;
  if (withImport) {
    data.writeUInt32LE(0x40000040, pe.table + 40 + 36);
    data.writeUInt32LE(8192, pe.optional + 120); data.writeUInt32LE(40, pe.optional + 124);
    data.writeUInt32LE(8256, 8192); data.writeUInt32LE(8352, 8204); data.writeUInt32LE(8288, 8208);
    data.writeBigUInt64LE(8320n, 8256); data.writeBigUInt64LE(8320n, 8288);
    data.write("ExitProcess\0", 8322); data.write("KERNEL32.dll\0", 8352);
  }
  writeFile(output, data, 0o755); sealNativePePages(output);
  return output;
}

/** Create independently editable producer, entrypoint and optional synthetic packing receipts.
 * Keep all sibling trees under a single owned directory. No image is executed. */
function releaseCandidate(t, target, { packed, transport, missingSdk } = {}) {
  const root = path.join(tempDir(t, "mom-native-qualification-"), "origin"), name = target === "win32" ? "mom.exe" : "mom";
  const executable = path.join(root, name), configFile = path.join(root, missingSdk ? "missing-sdk.json" : "config.json");
  if (missingSdk) {
    const raw = Buffer.alloc(64, 0x5a);
    raw.write("7f454c46", "hex");
    writeFile(executable, raw, 0o755);
  } else { writeExecutable(executable, target, transport); }
  const source = packed ? writeExecutable(path.join(root + ".unpacked", name), target) : executable;
  const configHash = missingSdk ? "a".repeat(64) : fileHash(writeJson(configFile, { version: 1 }));
  const producer = { configHash, ...candidateFlags };
  if (target === "win32") {
    Object.assign(producer, { target: "x86_64-pc-windows-msvc", artifact: fileBinding(source) });
    if (transport) { Object.assign(producer, { nativeRuntime: true, executed: false }); }
  } else {
    Object.assign(producer, { binary: source, bytes: fs.statSync(source).size, sha256: fileHash(source) });
    if (missingSdk) { producer.version = "0.9.4"; }
  }
  const producerFile = writeJson(path.join(path.dirname(source), "result.json"), producer);
  const record = { version: 1, target, ...candidateFlags, configFile, configHash,
    ...producerBinding(producerFile), source: binding(source), artifact: fileBinding(executable) };
  if (transport) { record.recipe = missingSdk ? { graph: {}} : { version: 1, graph: { fixture: target }}; }

  let packing, packingFile;
  if (packed) {
    const logs = {};
    for (const stage of [ "pack", "integrity", "restore" ]) {
      logs[stage] = binding(writeFile(path.join(root, stage + ".log"), stage + " successful\n"));
    }
    packing = { source: fileBinding(source), artifact: fileBinding(executable), restoredSha256: fileHash(source),
      payloadAudit: { exactOriginalBytes: true }, logs, ...candidateFlags };
    packingFile = writeJson(path.join(root, "result.json"), packing);
    record.packingReceipt = binding(packingFile);
  }
  const entrypoint = writeJson(path.join(root, "entrypoint.json"), record, missingSdk);
  return { root, executable, source, entrypoint, record, producerFile, producer, packingFile, packing };
}

/** Relocate the raw handoff and stub only the pinned UPX executable. The build tests deliberately
 * omit the producer SDK, while the runtime qualification tests retain the complete origin. */
function packingFixture(t, { target = "linux", missingSdk = true } = {}) {
  const original = releaseCandidate(t, target, { transport: true, missingSdk });
  const { entrypoint: entrypointPath, record: entry, producerFile: originalProducer } = original;
  const root = path.dirname(original.root), output = path.join(root, "packed"), transport = mkdir(path.join(root, "transport"));
  const producerReceiptPath = path.join(transport, "result.json"), sourcePath = path.join(transport, path.basename(original.source));
  const upx = writeFile(path.join(root, "upx"), "fixture UPX tool\n", 0o755), raw = fs.readFileSync(original.source);
  fs.copyFileSync(originalProducer, producerReceiptPath);
  writeFile(sourcePath, raw, fs.statSync(original.source).mode & 0o777);
  const calls = [];
  function packSpawn(command, args, options) {
    assert.equal(command, upx);
    calls.push(args.slice());
    const destination = args[args.indexOf("-o") + 1], input = args.at(-1);
    const stage = args.includes("--best") ? "pack" : args.includes("-d") ? "restore" : "integrity";
    if (stage === "pack") {
      assert.ok(args.includes("-o") && destination && input, "Fixture pack paths are missing");
      if (process.platform === "linux" && target === "linux") { assert.equal(fs.statSync(input).mode & 0o111, 0o111); }
      if (missingSdk) {
        const header = fs.readFileSync(input).subarray(0, 4);
        fs.writeFileSync(destination, Buffer.concat([ header, Buffer.from("packed fixture\n") ]), { mode: 0o600 });
      } else {
        fs.copyFileSync(input, destination);
        fs.appendFileSync(destination, "packed fixture bytes");
      }
    } else if (stage === "restore") {
      assert.ok(args.includes("-o") && destination, "Fixture restore path is missing");
      if (missingSdk) { fs.writeFileSync(destination, raw, { mode: 0o600 }); } else { fs.copyFileSync(sourcePath, destination); }
    } else { assert.ok(args.includes("-t"), "Fixture integrity check is missing"); }
    if (missingSdk && typeof options.stdio?.[2] === "number") { fs.writeSync(options.stdio[2], stage + " fixture\n"); }
    return { status: 0 };
  }
  const options = () => ({
    entrypointPath, entrypointSha256: fileHash(entrypointPath), sourcePath, sourceSha256: fileHash(sourcePath),
    producerReceiptPath, target, output, upx, upxSha256: fileHash(upx),
  });
  return { root, output, sourcePath, originalProducer, producerReceiptPath, entrypointPath, upx,
    producerHash: fileHash(originalProducer), entry, calls, packSpawn, writeEntry: () => writeJson(entrypointPath, entry, true), options };
}

const noticeName = "THIRD-PARTY-NOTICES.txt";

function minimalCandidate(t, target, name) {
  const root = tempDir(t, "mom-native-archive-");
  const executable = writeFile(path.join(root, name), Buffer.from(target === "win32" ? "MZ\0\0fixture" : "\x7fELFfixture"), 0o755);
  return { root, executable, entrypoint: path.join(root, "entrypoint.json"), record: { version: 1, target, buildOnly: true, artifact: fileBinding(executable) }};
}

// Both the packager and qualifier see the same flat archive. List and extract may be
// corrupted independently so a failure at one stage never masks a check at the next.
function archiveCandidate(t, target, { minimal, noOriginNotice, toolName = "cmake" } = {}) {
  const { packageNativeRelease } = require("../../scripts/package-native-release");
  const windows = target === "win32", name = windows ? "mom.exe" : "mom";
  const files = minimal ? minimalCandidate(t, target, name) : releaseCandidate(t, target);
  const { root, executable: binary, entrypoint: entry, record: receipt } = files;
  const notice = writeFile(path.join(root, noticeName), "Third-party notices fixture.\n", 0o644);
  if (!noOriginNotice) { receipt.notices = fileBinding(notice); }
  const tool = writeFile(path.join(root, toolName), "fixture tool");
  const archive = path.join(root, `mom-v0.9.4-${windows ? "win.zip" : "lin.tgz"}`);
  const write = () => writeJson(entry, receipt);
  write();
  const archiver = archiveTool(binary, notice, tool), { state, spawn } = archiver;
  function run(late) {
    state.noticeForArchive = late?.notices ?? notice;
    state.packaging = true;
    state.types = undefined;
    return packageNativeRelease(entry, tool, "0.9.4", spawn, late);
  }
  return { root, binary, name, windows, notice, tool, entry, archive, receipt, write, run,
    producerFile: files.producerFile, ...archiver };
}

// Qualification starts from a sealed package. Its recorded producer may be unavailable.
function packagedCandidate(t, platform, { producerTool, toolName } = {}) {
  const f = archiveCandidate(t, platform, { toolName });
  const packageFile = path.join(f.root, "native-package.json");
  const packageReceipt = { version: 1, entrypoint: f.entry, entryHash: fileHash(f.entry), executable: f.receipt.artifact,
    tool: producerTool || binding(f.tool), archive: fileBinding(writeFile(f.archive, "archive fixture")), notices: f.receipt.notices,
    members: [ f.name, noticeName ], exactOriginalBytes: true, buildOnly: true, publicationQualified: false };
  const writePackage = () => writeJson(packageFile, packageReceipt);
  writePackage();
  return { ...f, packageFile, packageReceipt, writePackage };
}

// A late-notice package must extract from its private staging directory, including the packed executable.
function archiveTool(binary, notice, tool, { staged = false } = {}) {
  const name = path.basename(binary), windows = name === "mom.exe";
  const state = { listing: [ name, noticeName ], noticeForArchive: notice, stagedModes: [],
    toolCommands: new Set([ tool ]), packaging: staged };
  const types = () => [ binary, state.noticeForArchive ].map(file => {
    const mode = !windows && file === binary && state.packaging ? "-rwxr-xr-x" : "-rw-r--r--";
    const owner = state.packaging ? "user group" : "fixture fixture";
    const date = state.packaging ? "Jan 01" : "Jun 1";
    return `${mode} 0 ${owner} ${fs.statSync(file).size} ${date} 00:00 ${path.basename(file)}`;
  });
  state.types = types();
  const calls = [], extractions = [];
  function spawn(command, args, options) {
    if (state.packaging) {
      assert.equal(command, tool);
      if (options.env) {
        assert.equal(options.env.TZ, "UTC");
        assert.equal(options.env.SOURCE_DATE_EPOCH, "315532800");
      }
    } else { assert.ok(state.toolCommands.has(command)); }
    calls.push({ command, args, options });
    assert.deepEqual(args.slice(0, 2), [ "-E", "tar" ]);
    const op = args[2], archiveArg = args[3];
    assert.ok(op);
    assert.ok(archiveArg, "Fixture archive path is missing");
    if (state.fail === op) { return { status: 3, stdout: "", stderr: "fixture failure" }; }
    if (op === "cf" || op === "czf") {
      if (state.captureModes) { state.stagedModes = [ name, noticeName ].map(m => fs.statSync(path.join(options.cwd, m)).mode & 0o777); }
      fs.writeFileSync(archiveArg, staged ? "fixture archive\n" : "archive fixture");
    } else if (op === "tf" || op === "tvf") {
      if (op === "tf" && state.rewriteBeforeTf) { transientRewriteRestore(state.rewriteBeforeTf); }
      if (op === "tf" && state.edit) { fs.appendFileSync(state.edit, " "); }
      const eol = state.crlfListings ? "\r\n" : "\n";
      const lines = op === "tf" ? state.listing : state.types ?? types();
      return { status: 0, stdout: lines.join(eol) + eol, stderr: "" };
    } else {
      assert.equal(op, "xf");
      assert.ok(typeof options.cwd === "string" && options.cwd, "Archive working directory is missing");
      extractions.push(options.cwd);
      const exe = path.join(options.cwd, name), data = path.join(options.cwd, noticeName);
      for (const [ original, target, mode ] of [[ binary, exe, 0o755 ], [ state.noticeForArchive, data, 0o644 ]]) {
        const source = staged ? path.join(path.dirname(options.cwd), "input", path.basename(target)) : original;
        fs.copyFileSync(source, target);
        if (staged) { fs.chmodSync(target, mode); }
      }
      if (state.corrupt === "link" || state.corrupt === "symlink") {
        fs.unlinkSync(data);
        if (state.corrupt === "link") { fs.linkSync(exe, data); } else { fs.symlinkSync(name, data); }
      }
      if (state.corrupt === "setuid") { fs.chmodSync(exe, 0o4755); }
      if (state.corrupt === "mode") { fs.chmodSync(data, 0o755); }
      if (state.corrupt === "binary") { fs.appendFileSync(exe, "bad"); }
      if (state.corrupt === "notice") { fs.appendFileSync(data, "bad"); }
    }
    return { status: 0, stdout: "", stderr: "" };
  }
  return { calls, extractions, state, spawn };
}

const suffix = "ci-123456789-1";

// Construct the actual handoff from files staged for this job, independently of the CI consumer.
function ciRun(t, target) {
  const { packState } = require("../../scripts/native-ci-job");
  const temp = fs.realpathSync(tempDir(t, "mom-native-ci-")), platform = target === "win32" ? "windows" : "linux";
  const binary = target === "win32" ? "mom.exe" : "mom", staging = path.join(temp, "staging");
  const stateRoot = mkdir(path.join(temp, "state")), incoming = mkdir(path.join(temp, "incoming"));
  const roots = { original: `native-${platform}-application-build-${suffix}`, packed: `native-${platform}-packed-build-${suffix}` };
  const tree = { original: path.join(staging, roots.original), packed: path.join(staging, roots.packed) };
  const env = { RUNNER_TEMP: temp, MOM_NATIVE_CI_SUFFIX: suffix, NATIVE_PLATFORM: target, GITHUB_OUTPUT: path.join(temp, "outputs") };
  const pin = file => ({ file, sha256: fileHash(path.join(tree.original, file)) });
  const handoff = raw => ({
    version: 1, format: `mom-${platform}-application-build-handoff-v1`, runAttempt: suffix,
    target: target === "win32" ? "x86_64-pc-windows-msvc" : "x86_64-unknown-linux-gnu",
    artifact: { file: binary, bytes: fs.statSync(raw).size, sha256: fileHash(raw) }, config: pin("application-config.json"),
    producerReceipt: pin("result.json"), entrypointReceipt: pin("entrypoint.json"),
    buildOnly: true, executed: false, publicationQualified: false,
  });
  function sealTree(name) {
    const archive = path.join(incoming, name + ".tar");
    fs.rmSync(archive, { force: true });
    packState(archive, staging, [ name ], 60000);
    return fileHash(archive);
  }
  return { temp, binary, env, roots, tree, stateRoot, incoming, handoff, sealTree };
}

function packingTool(t, calls, failFirst = false) {
  const catalog = require("../../scripts/native-packing-tool.json");
  const archive = "fixture upx archive", executable = "fixture upx";
  for (const [ key, data ] of Object.entries({ archive, executable })) {
    const entry = catalog[key], { bytes, sha256: digest } = entry;
    Object.assign(entry, { bytes: Buffer.byteLength(data), sha256: sha256(data) });
    t.after(() => Object.assign(entry, { bytes, sha256: digest }));
  }
  return (command, args, options) => {
    calls.push({ stage: command, args });
    if (command === "curl") {
      const fail = failFirst && calls.length === 1;
      fs.writeFileSync(args[args.indexOf("--output") + 1] || "", fail ? "fixture" : archive);
      return { status: fail ? 56 : 0 };
    }
    if (command !== "tar") { throw new Error("Unexpected external command: " + command); }
    fs.writeSync(options.stdio[1], executable);
    return { status: 0 };
  };
}



const releaseKeys = [ "MOM_NATIVE_SDK", "MOM_NATIVE_OUTPUT", "MOM_NATIVE_UPX", "MOM_NATIVE_UPX_SHA256" ];
function unconfiguredEnv() {
  return Object.fromEntries(Object.entries(process.env).filter(([ name ]) => !releaseKeys.includes(name.toUpperCase())));
}

function noticeAssembly(root, component = "fixture", text = "Reviewed upstream license text.\n") {
  const source = writeFile(path.join(root, "reviewed-license.txt"), text), dir = path.join(root, "notice-assembly");
  const { fingerprint, notice } = assembleNativeNotices([{ component, ...binding(source) }], dir);
  const receipt = binding(path.join(dir, "native-notices.json"));
  return { source, receipt, input: { path: notice.path, sha256: notice.sha256, receipt },
    assembly: { receiptPath: receipt.path, receiptSha256: receipt.sha256, fingerprint, notice }};
}

function selectAssembly(f, pin) {
  const selected = noticeAssembly(f.root, "Synthetic component", "Synthetic reviewed license text\n");
  if (pin !== undefined) { selected.receipt.sha256 = pin; }
  editJson(f.config, cfg => { cfg.notices = selected.input; });
  return selected;
}

function releaseStubs(config, win, state, calls, packs) {
  const build = kind => (input, out, env) => {
    calls.push({ kind, config: input, output: out, env });
    if (state.fail) { throw new Error("fixture compile failed"); }
    const configHash = fileHash(input), file = writeFile(path.join(out, kind === "windows" ? "mom.exe" : "mom"), "source-built fixture");
    if (state.changed) { fs.appendFileSync(input, " "); }
    if (state.noticeChanged) { fs.appendFileSync(state.noticeChanged, " "); }
    if (!state.missingReceipt) {
      const { sha256, bytes } = fileBinding(file);
      writeJson(path.join(out, "result.json"), kind === "windows"
        ? { version: 1, configHash, artifact: { path: file, bytes, sha256 },
          target: state.wrongReceiptTarget ? "x86_64-w64-windows-gnu" : "x86_64-pc-windows-msvc", buildOnly: true, publicationQualified: false, executed: false }
        : { version: require("../../package.json").version, configHash, binary: file,
          sha256: state.badReceiptHash ? "0".repeat(64) : sha256, bytes, buildOnly: true, publicationQualified: false });
    }
    return kind === "windows"
      ? { artifact: { path: state.badOutput ? "relative" : file }, application: state.probe ? null : {}, executed: Boolean(state.executed), buildOnly: true }
      : { binary: state.badOutput ? "relative" : file };
  };
  const pack = options => {
    packs.push(options);
    if (state.packFail) { throw new Error("fixture packing failed"); }
    const file = path.join(mkdir(options.output), win ? "mom.exe" : "mom"); fs.copyFileSync(options.source, file);
    if (state.receiptChangedDuringPack) { fs.appendFileSync(path.join(path.dirname(options.source), "result.json"), " "); }
    if (state.packChanged) { fs.appendFileSync(config, " "); }
    const source = fileBinding(options.source);
    const logs = Object.fromEntries([ "pack", "integrity", "restore" ].filter(s => !(state.packMissingLog && s === "restore")).map(s => {
      const log = writeFile(path.join(options.output, s + ".log"), s + " fixture\n");
      return [ s, { path: log, sha256: state.packBadLogHash && s === "integrity" ? "0".repeat(64) : fileHash(log) }];
    }));
    const result = { source, artifact: fileBinding(file), restoredSha256: source.sha256,
      tool: { path: options.upx, sha256: options.upxSha256 }, payloadAudit: { exactOriginalBytes: true }, logs,
      recipe: { files: {}, graph: {}}, commands: [], buildOnly: true, publicationQualified: false };
    if (!state.packMissingReceipt) { writeJson(path.join(options.output, "result.json"), state.packMismatchReceipt ? { ...result, scope: "tampered" } : result); }
    if (state.changedSource) { fs.appendFileSync(options.source, " "); }
    if (state.changedArtifact) { fs.appendFileSync(file, " "); }
    return result;
  };
  return { build, pack };
}

/** Stub only existing compiler/packer boundaries; the public orchestration is real.
 * No compiler, VM, GPU, network connection or resulting miner is executed. */
function releaseBuilder(t, win = false, state = {}) {
  const root = tempDir(t, "mom-native-entry-$-"), config = path.join(root, "sdk.json"), output = path.join(root, "output");
  const tool = writeFile(path.join(root, "packer"), "pinned fixture");
  writeJson(config, win ? { version: 1, windowsSdk: {}, application: {}} : { version: 1 });
  const packing = { upx: tool, upxSha256: fileHash(tool) }, calls = [], packs = [];
  const { build, pack } = releaseStubs(config, win, state, calls, packs);
  // Several cases can share a test context. Restore its previous fixture before replacing the same methods.
  t.mock.reset();
  t.mock.method(linux, "buildNativeRelease", build("linux"));
  t.mock.method(windows, "buildNativeWindowsController", build("windows"));
  t.mock.method(packer, "packNativeRelease", pack);
  return { root, config, output, entry: path.join(output, "entrypoint.json"), packing, calls, packs, state,
    run: (packed = false, env = {}) => require("../../scripts/build-release").buildNativeArtifact(config, output, packed ? packing : undefined, env) };
}

// Invoked only by the child process preload. No compiler or archive command can run.
function installReleaseStubs() {
  const { build, pack } = releaseStubs(undefined, false, {}, [], []);
  linux.buildNativeRelease = build("linux");
  packer.packNativeRelease = pack;
  require("node:child_process").spawnSync = () => { throw new Error("Legacy archive producer must not run for a configured native build"); };
}

module.exports = {
  assertTransientRewrite, binding, fileBinding, makeSummary, producerBinding, releaseCandidate, packingFixture,
  archiveCandidate, packagedCandidate, archiveTool, noticeName, ciRun, packingTool, suffix,
  releaseBuilder, installReleaseStubs, noticeAssembly, selectAssembly, releaseKeys, unconfiguredEnv,
};
