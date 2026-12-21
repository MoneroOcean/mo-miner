"use strict";

const fs = require("node:fs"), path = require("node:path");
const { canonicalExecutable, ciBuildJobs, ioOpenSslChildTimeout, runNode, runNodeProcessGroup } = require("./native-ci-job");
const { writeJsonExclusive } = require("./build-source-inputs");
const { verifyZstdArchive } = require("./fetch-native-sdk-sources");
const { extractState, listState, packState, temp } = require("./native-ci-tar");
const { linuxSysrootToolchain } = require("./native-linux-sysroot");
const { hermesStatePaths, openmpStatePaths, provisionOneApi,
  restoreSources, verifyHermesSource, verifyIoSource, zstdStatePaths } = require("./native-ci-linux-sources");
const { auditHermesSdk, hermesBuildCommand, hermesBuildTools, ioBuildTools, ioOpenSslRecipe,
  linuxZstdTools, openmpBuildTools, openmpRecipe, zstdRecipe } = require("./native-linux-support");

/** @param {ReturnType<typeof import("./native-ci-linux-sources").ciPaths>} paths */
function ioFinalTar(paths) {
  return path.join(paths.runnerTemp, "native-linux-io-openssl-sdk-" + paths.suffix + ".tar");
}

/** Verify both SDK receipts and exact original inputs before any same-run SDK state is retained.
 * @param {import("./native-linux-support").IoPaths & {env:NodeJS.ProcessEnv}} paths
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

module.exports = { auditIoOpenSsl, buildHermesSdk, buildIoOpenSsl, buildOpenmpSdk, buildZstdSdk, ioFinalTar };
