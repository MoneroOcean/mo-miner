"use strict";

// Cross-build plans consume admitted paths. Callers own staging, execution and time budgets.
const fs = require("node:fs"), path = require("node:path"), { isSha256, isRecord } = require("./build-source-inputs");

const windowsTarget = /** @type {const} */ ("x86_64-w64-windows-gnu"), systemLib = "/usr/lib/x86_64-linux-gnu";

/** Preserve the local toolchain's recorded input order. CI also pins the transferred generators and host tools.
 * @param {string} sources @param {string} sdk @param {string} resources @param {number} jobs
 * @param {{cmake:string,ninja:string}} tools @param {{toolchain:string,inputs:Record<string,string>}} result
 * @param {{compiler:string,extra:string[]}} [host] */
function jitConfig(sources, sdk, resources, jobs, { cmake, ninja }, result, host) {
  const { toolchain } = result, keys = Object.keys(result.inputs), { jitSdkConfig } = require("./build-native-jit-sdk"),
    base = { version: 1, target: "windows", sources, sdk, resources };
  if (!host) { return jitSdkConfig({ ...base, tools: { cmake, ninja, toolchain }, inputs: keys, jobs }); }
  const { compiler, extra } = host;
  return jitSdkConfig({ ...base, tools: { cc: compiler, cxx: compiler, cmake, ninja, toolchain }, jobs,
    inputs: [ ...new Set([ ...keys, ...extra, compiler, cmake, ninja ]) ].sort() });
}

/** @param {string} bin @param {string} [llvmNm] */
function isolationTools(bin, llvmNm = path.join(bin, "llvm-nm")) {
  return { llvmAr: path.join(bin, "llvm-ar"), llvmNm, llvmObjcopy: path.join(bin, "llvm-objcopy") };
}

/** The static DPC++ descriptor has a narrower import set than the final application.
 * @param {unknown} llvmDescriptor @param {{io:unknown,hermes:unknown}} support
 * @param {{artifacts:Record<string,string>}} hermesAot @param {string} toolRoot @param {string[]} [allowedImports] */
function controllerInputs(llvmDescriptor, { io, hermes }, hermesAot, toolRoot, allowedImports = [
  "advapi32.dll", "cfgmgr32.dll", "dbghelp.dll", "kernel32.dll", "ntdll.dll", "ole32.dll", "oleaut32.dll",
  "setupapi.dll", "shell32.dll", "shlwapi.dll", "version.dll" ]) {
  return { llvmDescriptor, io, hermes, hermesAot,
    tools: { shermaot: hermesAot.artifacts["compiler"], llvmReadobj: path.join(toolRoot, "llvm-readobj") },
    allowedImports };
}

/** CI adds the transfer pins after validating the same five GPU graphs.
 * @param {string} core @param {string[]} gpuReceipts @param {string} bin @param {string} cudaRoot
 * @param {string} hipInclude @param {string} hipDriverLibrary @param {string} dpcppComponent
 * @param {string} hostComponent @param {string} cudaImages @param {unknown[]} [gpuHandoffs] */
function applicationInputs(core, gpuReceipts, bin, cudaRoot, hipInclude, hipDriverLibrary,
  dpcppComponent, hostComponent, cudaImages, gpuHandoffs) {
  const cudaInclude = path.join(cudaRoot, "include"), { llvmAr, llvmObjcopy } = isolationTools(bin);
  return { core, gpuReceipts, ...(gpuHandoffs ? { gpuHandoffs } : {}),
    defaultCompiler: "dpcpp", tools: { llvmAr, llvmObjcopy },
    sdk: { libraries: [], wholeArchives: [], objects: [], includeRoots: [ cudaInclude, hipInclude ],
      nvmlHeader: path.join(cudaInclude, "nvml.h"), hipDriverLibrary, dpcppComponent, hostComponent, cudaImages }};
}

/** Keep workspace tools ahead of ambient PATH and load only the selected DPC++ and Intel runtimes.
 * @param {string} dpcpp @param {string} intel @param {string} llvm @param {string[]} [localBins] */
function dpcppEnvironment(dpcpp, intel, llvm, localBins) {
  const bin = path.join(dpcpp, "bin"), intelBin = path.join(intel, "bin"),
    bins = localBins ? [ ...localBins, intelBin, bin, llvm ] : [ bin, intelBin, llvm, "/usr/local/bin" ];
  return { PATH: [ ...new Set([ ...bins, "/usr/bin", "/bin" ]) ].join(":"),
    LD_LIBRARY_PATH: [ path.join(dpcpp, "lib"), path.join(intel, "lib"), systemLib ].join(":") };
}

/** @param {any} graph @param {string} profile @param {string} config @param {string} hash */
function matchesGpuReceipt(graph, profile, config, hash) {
  return graph.version === 1 && graph.profile === profile && graph.configFile === config &&
    graph.factory === "mom_native_gpu_" + profile.replaceAll("-", "_") &&
    isSha256(graph.configSha256) && graph.configSha256 === hash;
}

/** Freeze one descriptor and its pathname through a bounded read, including nanosecond timestamps.
 * @param {string} file @param {number} limit @param {string} label
 * @param {(actual:string,expected:string)=>boolean} [samePath] */
function boundedBytes(file, limit, label, samePath = (a, b) => a === b) {
  const inspect = () => fs.lstatSync(file, { bigint: true, throwIfNoEntry: false }), before = inspect();
  if (!before?.isFile() || before.nlink !== 1n || before.size < 1n || before.size > BigInt(limit) ||
      !samePath(fs.realpathSync(file), file)) {
    throw new Error(label + " is missing, aliased or unbounded; expected a bounded canonical regular file: " + file);
  }
  /** @param {fs.BigIntStats | undefined} stat */
  const matches = stat => stat?.isFile() && stat.nlink === 1n && stat.dev === before.dev &&
    stat.ino === before.ino && stat.size === before.size && stat.mtimeNs === before.mtimeNs &&
    stat.ctimeNs === before.ctimeNs,
    flags = fs.constants, fd = fs.openSync(file, flags.O_RDONLY | flags.O_NONBLOCK | (flags.O_NOFOLLOW || 0));
  try {
    if (!matches(fs.fstatSync(fd, { bigint: true }))) { throw new Error(label + " changed while opening: " + file); }
    const data = Buffer.alloc(limit + 1);
    let size = 0;
    for (let n; size < data.length && (n = fs.readSync(fd, data, size, data.length - size, null));) { size += n; }
    if (BigInt(size) !== before.size || !matches(fs.fstatSync(fd, { bigint: true })) ||
        !matches(inspect()) || !samePath(fs.realpathSync(file), file)) {
      throw new Error(label + " changed during its bounded read: " + file);
    }
    return data.subarray(0, size);
  } finally { fs.closeSync(fd); }
}

/** Keep the bare CLR transport offline and independent of user and system Git configuration.
 * @param {NodeJS.ProcessEnv} env */
function hiprtcEnvironment(env) {
  const clean = Object.fromEntries(Object.entries(env).filter(([ key ]) => !key.startsWith("GIT_")));
  return { ...clean, GIT_ALLOW_PROTOCOL: "file", GIT_ATTR_NOSYSTEM: "1", GIT_CONFIG_GLOBAL: "/dev/null",
    GIT_CONFIG_NOSYSTEM: "1", GIT_NO_LAZY_FETCH: "1", GIT_NO_REPLACE_OBJECTS: "1", GIT_OPTIONAL_LOCKS: "0",
    GIT_TERMINAL_PROMPT: "0" };
}

/** Clone exactly the pinned commit. Each adapter supplies its own process runner.
 * @param {string} bare @param {string} output @param {string} revision
 * @param {(args:string[],label:string)=>string} git */
function checkoutHiprtc(bare, output, revision, git) {
  if (git([ "-C", bare, "rev-parse", "--verify", revision + "^{commit}" ], "source pin").trim() !== revision) {
    throw new Error("The selected ROCm CLR bare source does not contain the pinned HIPRTC revision");
  }
  git([ "clone", "--shared", "--no-checkout", "--", bare, output ], "source clone");
  git([ "-C", output, "checkout", "--detach", revision ], "source checkout");
  if (git([ "-C", output, "rev-parse", "HEAD" ], "pinned source check").trim() !== revision) {
    throw new Error("Windows HIPRTC checkout differs from its pinned ROCm CLR source revision");
  }
}

/** @param {string} source @param {string} descriptorFile @param {string} hipInclude @param {string} comgrResult
 * @param {string} resources @param {string} llvmAr @param {string} output */
function hiprtcConfig(source, descriptorFile, hipInclude, comgrResult, resources, llvmAr, output) {
  return { source, descriptorFile, hipInclude, comgrResult, deviceReceipt: path.join(resources, "result.json"),
    deviceInstall: path.join(resources, "install"), llvmAr, output };
}

/** @param {{bytes:number,url:string}} archive @param {string} output @param {number} seconds */
function cudartArgs(archive, output, seconds) {
  return [ "--fail", "--show-error", "--location", "--proto", "=https", "--proto-redir", "=https",
    "--max-redirs", "5", "--retry", "3", "--connect-timeout", "15", "--max-time", String(seconds),
    "--max-filesize", String(archive.bytes), "--output", output, archive.url ];
}

/** @type {(value:unknown)=>value is Record<string,any>} */
const record = isRecord;

module.exports = { checkoutHiprtc, hiprtcEnvironment, hiprtcConfig, cudartArgs, boundedBytes, applicationInputs,
  controllerInputs, dpcppEnvironment, isolationTools, jitConfig, matchesGpuReceipt, windowsTarget, systemLib, record };
