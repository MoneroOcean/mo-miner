"use strict";

// Release `core` stage of the standalone native build (spawned by build-native-release.js), run with the pinned Intel
// compilers. Core is compiled from binding.gyp's source and flag tables; neither node-gyp nor an Engineering build runs.
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { checkCommand, checkBuild, fileHash, nativeSourceInputs, verifySourceInputs, compilerIncludePaths,
  isBuildIncludeDirectory, gypTable, gypConditions } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const { buildJobs, compileNativeObjects, objectFailure, sourceCompileTimeout } = require("./native-object-cache");

// What node-gyp's common.gypi gives every Linux target, in its order. Core keeps it, so its objects stay those of the
// Engineering-built Core it replaced; the Node addon defines and Node's include directories change no Core object.
const gypDefines = [ "_GLIBCXX_USE_CXX11_ABI=1", "_FILE_OFFSET_BITS=64", "_LARGEFILE_SOURCE", "__STDC_FORMAT_MACROS" ];
const gypCflags = [ "-fPIC", "-pthread", "-Wall", "-Wextra", "-Wno-unused-parameter" ], gypReleaseCflags = [ "-m64", "-O3", "-fno-omit-frame-pointer" ],
  gypCflagsCc = [ "-fno-rtti", "-fno-exceptions", "-fno-strict-aliasing", "-std=gnu++20" ];
// Units whose native-runtime form differs from the addon's. They compile straight to objects; every other C and C++
// unit compiles to Intel LTO IR (the mom target's -flto) and is lowered at -O3 below, as the Engineering objects were.
const runtimeUnits = new Set([ "native/core.cpp", "native/job.cpp", "xmrig/crypto/common/VirtualMemory.cpp", "xmrig/hw/msr/Msr_linux.cpp" ]);
const runtimeFlags = [ "-DMOM_NATIVE_RUNTIME", "-fno-lto", "-ffunction-sections", "-fdata-sections" ];
const materializeFlags = [ "-c", "-x", "ir", "-O3", "-fPIC", "-fno-lto", "-ffunction-sections", "-fdata-sections" ];

/** List entries with `<@(variable)` expanded and, given a repository, `<!@(./scripts/<name>.sh args)` run as gyp runs it
 * for the portable x86-64 release. Any other gyp expression fails closed.
 * @param {any} table @param {unknown} items @param {string} [repo] @returns {string[]} */
function gypList(table, items, repo) {
  ensure(items === undefined || Array.isArray(items), "Unrecognized Core list in binding.gyp");
  return (/** @type {unknown[]} */ (items || [])).flatMap(item => {
    const variable = /^<@\(([a-z0-9_]+)\)$/.exec(String(item))?.[1], command = /^<!@\(\.\/(scripts\/[a-z-]+\.sh)((?: [a-z<>()_]+)*)\)$/.exec(String(item));
    if (variable) { return gypList(table, table.variables?.[variable], repo); }
    if (!command || !repo) {
      ensure(typeof item === "string" && !item.includes("<"), "Unrecognized Core entry in binding.gyp: " + String(item));
      return [ /** @type {string} */ (item) ];
    }
    const args = (command[2] || "").split(" ").filter(Boolean).map(arg => arg === "<(target_arch)" ? "x64" : arg);
    const result = spawnSync("bash", [ path.join(repo, command[1] || ""), ...args ], { cwd: repo, encoding: "utf8", timeout: 30000,
      env: { PATH: "/usr/bin:/bin", MOM_PORTABLE_BUILD: "1" }});
    ensure(!result.error && result.status === 0, "Core flag script failed: " + item + (result.stderr ? "\n" + result.stderr : ""));
    return result.stdout.split(/\s+/).filter(Boolean);
  });
}

/** Core's Linux compile units in archive order: the `mom` target with its non-Windows branch (runtime units last, as in
 * the archive it replaced), then the per-ISA targets that branch depends on.
 * @param {string} repo @param {string} uvInclude @returns {Array<{source: string, c: boolean, ir: boolean, flags: string[]}>} */
function linuxCoreUnits(repo, uvInclude) {
  const table = gypTable(fs.readFileSync(path.join(repo, "binding.gyp"), "utf8"));
  /** @param {unknown[]} found */
  const one = found => { ensure(found.length === 1, "Unrecognized Core target graph in binding.gyp"); return /** @type {any} */ (found[0]); };
  /** @param {string} name */
  const target = name => one((Array.isArray(table?.targets) ? table.targets : []).filter((/** @type {any} */ item) => item?.target_name === name));
  /** @param {string[]} names */ const defines = names => names.map(name => "-D" + name);
  /** @param {string[]} dirs */ const includes = dirs => dirs.map(dir => "-I" + path.join(repo, dir));
  /** @param {string[]} flags @param {unknown} removed */
  const without = (flags, removed) => flags.filter(flag => !gypList(table, removed).includes(flag));
  const mom = target("mom"), linux = one(gypConditions([ mom ], "OS=='win'", 2));
  const isa = one(gypConditions([ mom ], "OS!='win'").filter(body => body.dependencies)).dependencies;
  const momFlags = [ ...defines([ ...gypDefines, ...gypList(table, mom.defines) ]), ...includes(gypList(table, mom.include_dirs)), "-I" + uvInclude,
    ...without([ ...gypCflags, ...gypList(table, linux["cflags+"], repo), ...gypReleaseCflags ], mom["cflags!"]) ];
  const momCxx = without([ ...gypCflagsCc, ...gypList(table, linux["cflags_cc+"]) ], mom["cflags_cc!"]);
  const sources = [ ...gypList(table, mom.sources), ...gypList(table, linux.sources) ];
  ensure(sources.filter(source => runtimeUnits.has(source)).length === runtimeUnits.size && new Set(sources).size === sources.length,
    "binding.gyp lacks a Core runtime unit or repeats a source");
  const core = [ ...sources.filter(source => !runtimeUnits.has(source)), ...runtimeUnits ].map(source => {
    const c = /\.[cS]$/.test(source), runtime = runtimeUnits.has(source);
    return { source, c, ir: !runtime && !source.endsWith(".S"), flags: [ ...momFlags, ...(c ? [] : momCxx), ...(runtime ? runtimeFlags : []) ]};
  });
  return [ ...core, ...gypList(table, isa).map(name => {
    const body = one(gypConditions([ target(name) ], "OS!='win'")), [ source, ...extra ] = gypList(table, body.sources);
    ensure(Boolean(source?.endsWith(".c")) && !extra.length, "Per-ISA Core target must build one C file: " + name);
    return { source: /** @type {string} */ (source), c: true, ir: false, flags: [ ...defines([ ...gypDefines, ...gypList(table, body.defines) ]), ...includes(gypList(table, body.include_dirs)),
      ...without([ ...gypCflags, ...gypList(table, body["cflags+"]), ...gypReleaseCflags ], body["cflags!"]) ]};
  }) ];
}

function run(/** @type {string} */ command, /** @type {string[]} */ args, /** @type {string} */ log) {
  const result = spawnSync(command, args, { encoding: "utf8", timeout: sourceCompileTimeout, maxBuffer: 8 << 20 });
  fs.writeFileSync(log, (result.stdout || "") + (result.stderr || ""));
  checkCommand(result, () => "Core build failed: " + log + "\n" + (result.stderr || "").slice(-4096));
  return result.stdout;
}

/** Pin Intel's archiver instead of depending on an ambient (or missing) PATH entry. */
function selectCpuArchiver(/** @type {string} */ compiler, /** @type {string} */ log) {
  const output = run(compiler, [ "-print-prog-name=llvm-ar" ], log), selected = output.trim();
  if (!selected || selected.includes("\n") || selected.includes("\r") || !path.isAbsolute(selected) ||
      path.resolve(selected) !== selected) { throw new Error("Intel compiler did not select an absolute canonical llvm-ar"); }
  return pinCpuArchiver(selected);
}

function pinCpuArchiver(/** @type {string} */ executable) {
  const link = fs.lstatSync(executable, { bigint: true });
  ensure(link.isFile() && (link.mode & 0o111n) !== 0n && fs.realpathSync(executable) === executable,
    "Selected llvm-ar is not a canonical regular executable");
  const hash = fileHash(executable);
  return { path: executable, sha256: hash, dev: String(link.dev), ino: String(link.ino), size: String(link.size),
    mtimeNs: String(link.mtimeNs), ctimeNs: String(link.ctimeNs) };
}

function verifyCpuArchiver(/** @type {ReturnType<typeof pinCpuArchiver>} */ expected) {
  const actual = pinCpuArchiver(expected.path);
  if (actual.path !== expected.path || actual.sha256 !== expected.sha256 || actual.dev !== expected.dev ||
      actual.ino !== expected.ino || actual.size !== expected.size || actual.mtimeNs !== expected.mtimeNs ||
      actual.ctimeNs !== expected.ctimeNs) { throw new Error("Selected llvm-ar changed during CPU archive creation"); }
}

/** One cached compile per unit: LTO IR units to `ir-<n>.o`, the others straight to `cpu-<n>.o`.
 * @param {string} repo @param {string} output @param {ReturnType<typeof linuxCoreUnits>} units @param {{cc: string, cxx: string}} tools */
function cpuCompileCommands(repo, output, units, tools) {
  return units.map((unit, index) => {
    const source = path.join(repo, unit.source), object = path.join(output, (unit.ir ? "ir-" : "cpu-") + index + ".o"),
      depfile = path.join(output, `cpu-${index}.d`);
    return { command: unit.c ? tools.cc : tools.cxx, source, object, depfile, timeout: sourceCompileTimeout,
      args: [ ...unit.flags, "-MD", "-MF", depfile, "-c", source, "-o", object ]};
  });
}

/** Include the bounded repository view plus every existing selected include directory.
 * Relative include flags resolve from the same repository cwd used by the cache runner.
 * @param {{args: string[]}[]} commands @param {string} repo @param {string} output */
function cpuIncludeRoots(commands, repo, output) {
  const roots = new Set([ path.resolve(repo), path.resolve(output) ]);
  for (const { args } of commands) {
    for (const selected of compilerIncludePaths(args)) {
      const root = path.resolve(repo, selected);
      if (isBuildIncludeDirectory(root)) { roots.add(root); }
    }
  }
  return [ ...roots ];
}

function main() {
  const [ uvArg, outputArg ] = process.argv.slice(2), { CC: cc, CXX: cxx } = process.env;
  ensure(process.platform === "linux" && uvArg && outputArg && process.argv.length === 4,
    "Usage: CC=<icx> CXX=<icpx> node scripts/build-native-core.js <libuv include directory> <new output directory>");
  ensure(Boolean(cc && cxx && path.isAbsolute(cc) && path.isAbsolute(cxx)), "Core needs the pinned compilers as absolute CC and CXX");
  const repo = path.resolve(__dirname, ".."), uvInclude = path.resolve(uvArg), output = path.resolve(outputArg);
  ensure(fs.statSync(path.join(uvInclude, "uv.h"), { throwIfNoEntry: false })?.isFile() === true, "libuv include directory has no uv.h");
  const sourceState = nativeSourceInputs(repo, "cpu"), units = linuxCoreUnits(repo, uvInclude);
  fs.mkdirSync(output); // Refuse to overwrite evidence or an existing build directory.
  const archiver = selectCpuArchiver(/** @type {string} */ (cxx), path.join(output, "archiver.log"));
  const commands = cpuCompileCommands(repo, output, units, { cc: /** @type {string} */ (cc), cxx: /** @type {string} */ (cxx) });
  const compiled = compileNativeObjects({ repo, output, namespace: "linux/core", commands, includeRoots: cpuIncludeRoots(commands, repo, output),
    jobs: buildJobs(/** @type {Record<string, string>} */ (process.env)), finalize: true, liveObjects: commands.map(command => command.object) });
  const rows = commands.map((_, index) => {
    const result = compiled.objects[index], log = path.join(output, `cpu-${index}.log`);
    if (!result) { throw new Error("Native object cache returned an incomplete Core batch"); }
    fs.writeFileSync(log, (result.stdout || "") + (result.stderr || "") + (result.error ? result.error + "\n" : ""));
    return { log, result };
  });
  fs.writeFileSync(path.join(output, "commands.json"), JSON.stringify(commands.map((command, index) => ({ command: command.command,
    args: command.args, cacheHit: rows[index]?.result.cacheHit, status: rows[index]?.result.status })), null, 2) + "\n", { flag: "wx" });
  const failure = objectFailure("Core source build failed", rows);
  if (failure) { throw failure; }
  // Intel's LTO IR is newer than the GPU LLVM linker reads, so each module is lowered with its own compiler, keeping
  // target attributes and COMDAT groups; it is never flattened into one relocatable object.
  const objects = commands.map((command, index) => {
    if (!units[index]?.ir) { return command.object; }
    const object = path.join(output, `cpu-${index}.o`);
    run(/** @type {string} */ (cxx), [ ...materializeFlags, command.object, "-o", object ], path.join(output, `cpu-${index}.lower.log`));
    return object;
  });
  const archives = [ "libirc.a", "libsvml.a" ].map(name => {
    const runtime = run(/** @type {string} */ (cxx), [ `-print-file-name=${name}` ], path.join(output, `${name}.log`)).trim();
    if (!path.isAbsolute(runtime) || !fs.existsSync(runtime)) { throw new Error(`Static Intel CPU runtime is missing: ${name}`); }
    return runtime;
  });
  // Archive members, not one merged object: the GPU linker keeps the original COMDAT groups and drops unused runtime code.
  const combined = path.join(output, "cpu-core.a");
  verifyCpuArchiver(archiver);
  try {
    run(archiver.path, [ "qcLs", combined, ...objects, ...archives ], path.join(output, "combine.log"));
  } finally {
    verifyCpuArchiver(archiver);
  }
  verifySourceInputs(sourceState, nativeSourceInputs(repo, "cpu"), "Native Core");
  const objectCache = { cacheHits: compiled.cacheHits, cacheMisses: compiled.cacheMisses, cacheRoot: compiled.cacheRoot, ninja: compiled.ninja };
  fs.writeFileSync(path.join(output, "inputs.json"), JSON.stringify({ units: units.map(unit => unit.source), objects, archives, sourceState,
    objectCache, objectSha256: fileHash(combined), archiver: { path: archiver.path, sha256: archiver.sha256 }, gpu: true, portable: true,
    scope: "Real Core with unresolved GPU entrypoints; must link maintained SYCL objects" }, null, 2) + "\n");
  console.log(combined);
}

module.exports = { linuxCoreUnits, cpuCompileCommands, cpuIncludeRoots, selectCpuArchiver, verifyCpuArchiver };
if (require.main === module) { try { main(); } catch (error) { console.error(error); process.exitCode = 1; } }
