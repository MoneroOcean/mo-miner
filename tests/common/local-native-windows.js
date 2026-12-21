"use strict";

// Inert inputs only. Each coordinator supplies its own producer behavior and checks.
const fs = require("node:fs"), path = require("node:path"), { plainTempDir } = require("./temp-dir");
const local = require("../../scripts/build-local-native-sdk"),
  { fileHash } = require("../../scripts/build-source-inputs");
const repo = path.resolve(__dirname, "../.."), localBuildId = "12345678-1234-4234-9234-123456789abc";

/** @param {import("node:test").TestContext} t @param {string} stage */
function workspaceFixture(t, stage) {
  const base = plainTempDir(t, "mom-local-windows-" + stage + "-");
  const workspace = local.admitWorkspace(path.join(base, "workspace"), fs.realpathSync(repo));
  return { base, workspace, support: local.supportPaths(workspace) };
}

/** @param {string} file @param {string} text @param {number} [mode] */
function write(file, text, mode) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
  if (mode !== undefined) { fs.chmodSync(file, mode); }
  return file;
}

/** @param {string} file @param {unknown} value */
function save(file, value) { return write(file, JSON.stringify(value, null, 2) + "\n"); }

/** @param {string} root @param {Record<string,string>} files */
function writeFiles(root, files) {
  return Object.fromEntries(Object.entries(files).map(([ name, text ]) => [
    name, fileHash(write(path.join(root, name), text)),
  ]));
}

/** @param {string} root @param {string} [compiler] */
function jitTools(root, compiler = root) {
  return {
    cmake: path.join(root, "cmake"), ninja: path.join(root, "ninja"),
    cc: path.join(compiler, "icx"), cxx: path.join(compiler, "icpx"),
  };
}

/** @param {string} [root] @param {string} [compiler] */
function toolsFixture(root = "/fixture", compiler = root) {
  return { git: path.join(root, "git"), ...jitTools(root, compiler), systemdRun: path.join(root, "systemd-run") };
}

/**
 * @param {string} workspace @param {string} result @param {string} descriptor
 * @param {string} files @param {string} overlay
 */
function hostSdk(workspace, result, descriptor, files, overlay) {
  return {
    root: path.join(workspace, "windows-host-sdk/sdk"),
    pins: {
      resultSha256: result.repeat(64), descriptorSha256: descriptor.repeat(64),
      filesSha256: files.repeat(64), overlaySha256: overlay.repeat(64),
    },
  };
}

/** @param {string} workspace @param {string} descriptor @param {string} provenance */
function llvmSdk(workspace, descriptor, provenance) {
  const paths = require("../../scripts/build-local-native-windows-llvm-sdk").localWindowsLlvmSdkPaths(workspace);
  return {
    workspace, root: paths.root, output: paths.output, descriptor: paths.descriptor,
    provenance: paths.provenance, descriptorSha256: descriptor.repeat(64), provenanceSha256: provenance.repeat(64),
  };
}

/**
 * @param {string} workspace @param {string} manifest @param {string} profile
 * @param {string} emitter @param {string} linux
 */
function jitResources(workspace, manifest, profile, emitter, linux) {
  const root = path.join(workspace, "windows-jit-resources");
  return {
    workspace, root, target: "x86_64-w64-windows-gnu",
    resources: { root: path.join(root, "resources"), manifestSha256: manifest.repeat(64) },
    profile: { sha256: profile.repeat(64) }, emitter: { receiptSha256: emitter.repeat(64) },
    linux: { manifestSha256: linux.repeat(64) },
  };
}

/** @param {ReturnType<typeof toolsFixture>} tools */
function coordinator(tools) {
  const calls = /** @type {Array<{name:string,args:any[]}>} */ ([]);
  /** @param {string} name @param {...any} args */
  function record(name, ...args) { calls.push({ name, args }); }
  // A CI job's own MOM_BUILD_JOBS must not leak into the default.
  const dependencies = {
    environment: { MOM_BUILD_JOBS: "2" },
    verifyScope() { record("scope"); },
    resolveTools() { record("tools"); return tools; },
  };
  return { calls, record, dependencies };
}

module.exports = {
  repo, localBuildId, workspaceFixture, write, save, writeFiles, jitTools,
  toolsFixture, hostSdk, llvmSdk, jitResources, coordinator,
};
