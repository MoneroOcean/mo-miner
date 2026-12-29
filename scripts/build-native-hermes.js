"use strict";

// Build-only SDK production from the same original Static Hermes used by the controller.
// Never modify an Engineering checkout, fetch a moving revision, or execute MoM here.
const fs = require("node:fs"), path = require("node:path");
const { existingEntry, checkBuild, buildPathsOverlap,
  containsBuildPath, fileHash, sourceInputs, verifySourceInputs, readBuildText, cmakeTargets,
  controllerCmake, hasControlChar, verifyHashes, writeJsonExclusive, parseCMakeCache,
  runChecked, runCliMain, runLoggedCommand } = require("./build-source-inputs");
const { nativeSdkEnvironment } = require("./build-environment"), { isStaticArchive } = require("./native-audit"),
  { requireLinuxSysroot, linuxSysrootRecord } = require("./native-linux-sysroot");
const repo = path.resolve(__dirname, "..");
const hermes = require("./pins").selectPin("git", "hermes"), hermesPins = Object.freeze({ revision: hermes.revision, promiseSha256: hermes.promiseSha256 });

/** @typedef {{git: string, cmake: string, cc: string, cxx: string, ninja: string}} HermesTools */

/** Reviewed source patches applied on `platform`. @param {NodeJS.Platform} platform */
const hermesPatches = platform => [ "runtime/hermes-host-rejections.patch", ...(platform === "win32" ? [ "runtime/hermes-clang-cl.patch" ] : []) ];

/** Repository files whose hashes identify the Hermes producer on `platform`. The producer, the Windows CI controller
 * and both handoff admissions must agree, so they all take the list from here. @param {NodeJS.Platform} platform */
const hermesRecipeFiles = platform => [ "scripts/build-native-hermes.js", "scripts/build-source-inputs.js", "scripts/build-environment.js",
  "scripts/native-audit.js", "scripts/native-linux-sysroot.js", ...hermesPatches(platform) ];

/** One original-source recipe for native Linux and Windows build hosts; Windows uses the static CRT and the
 * already-reviewed clang-cl fix; Linux selects the glibc sysroot toolchain file. No target-name/GPU-specific policy.
 * @param {string} input @param {string} output @param {HermesTools} tools @param {number} jobs
 * @param {NodeJS.Platform} [platform] @param {string} [toolchain] */
function hermesSdkPlan(input, output, tools, jobs, platform = process.platform, toolchain) {
  const configureProject = controllerCmake({ tools, jobs, platform, toolchain },
    [ "cc", "cmake", "cxx", "git", "ninja" ], [ input, output ],
    "Hermes SDK needs Linux/Windows, explicit absolute source/output/tools and jobs in 1..16");
  checkBuild(!buildPathsOverlap(input, output) && !containsBuildPath(repo, output),
    "Hermes SDK output must not overlap sources or the maintained repository");
  const source = path.join(output, "source"), build = path.join(output, "build"), windows = platform === "win32";
  const configure = configureProject(source, build, [
    "-DBUILD_SHARED_LIBS:BOOL=OFF", "-DHERMES_BUILD_SHARED_JSI:BOOL=OFF", "-DHERMES_ENABLE_DEBUGGER:BOOL=OFF",
    "-DHERMES_ENABLE_INTL:BOOL=OFF", "-DHERMES_ENABLE_NAPI:BOOL=OFF", "-DHERMES_ENABLE_TEST_SUITE:BOOL=OFF", "-DHERMES_ENABLE_WERROR:BOOL=OFF",
    "-DHERMES_ENABLE_TOOLS:BOOL=ON", "-DHERMESVM_INTERNAL_JAVASCRIPT_NATIVE:BOOL=ON", "-DHERMESVM_ALLOW_JIT:STRING=0",
  ]);
  const compile = cmakeTargets(tools.cmake, build, jobs, "shermes", "hermesvmlean_a", "hermesPublic", "jsi",
    "boost_context");
  const archive = (/** @type {string} */ name) => windows ? name + ".lib" : "lib" + name + ".a";
  return { source, build, configure, compile, patches: hermesPatches(platform),
    artifacts: { compiler: path.join(build, "bin", windows ? "shermes.exe" : "shermes"), runtime: path.join(build, "lib", archive("hermesvmlean_a")),
      public: path.join(build, "public/hermes/Public", archive("hermesPublic")), jsi: path.join(build, "jsi", archive("jsi")),
      context: path.join(build, "external/boost/boost_1_86_0/libs/context", archive("boost_context")) }};
}

/** Hash the pinned checkout's tracked bytes, not .git or generated build caches. Source preparation uses a fresh local
 * clone, so untracked input files cannot shadow SDK headers. @param {string} source @param {string} names */
function hermesSourceFiles(source, names) {
  const rows = names.split("\0").filter(Boolean), files = /** @type {Record<string, string>} */ ({});
  checkBuild(rows.length && rows.length <= 100000 && new Set(rows).size === rows.length && !rows.some(name =>
    path.isAbsolute(name) || name.includes("\\") || hasControlChar(name) ||
    name.split("/").some(part => !part || part === "." || part === "..")),
  "Invalid bounded Hermes source inventory");
  let bytes = 0;
  for (const name of rows) {
    const parts = name.split("/");
    let file = source;
    for (const [ index, part ] of parts.entries()) {
      file = path.join(file, part); const stat = fs.lstatSync(file);
      if (stat.isSymbolicLink() || (index === parts.length - 1 ? !stat.isFile() : !stat.isDirectory())) {
        throw new Error("Hermes sources must be bounded regular files");
      }
    }
    const stat = fs.statSync(file);
    if ((bytes += stat.size) > (1 << 30)) { throw new Error("Hermes sources must be bounded regular files"); }
    files[name] = fileHash(file);
  }
  return files;
}

function validateHermesCMakeCache(/** @type {ReturnType<typeof hermesSdkPlan>} */ plan, /** @type {NodeJS.Platform} */ platform = process.platform) {
  const values = parseCMakeCache(readBuildText(path.join(plan.build, "CMakeCache.txt"), 1 << 20), "Duplicate Hermes CMake cache entry");
  const expected = new Map([[ "CMAKE_HOME_DIRECTORY", plan.source ], [ "CMAKE_CACHEFILE_DIR", plan.build ], [ "CMAKE_GENERATOR", "Ninja" ]]);
  for (const arg of plan.configure) {
    const match = arg.match(/^-D([^:=]+)(?::[^=]+)?=(.*)$/);
    if (match) { expected.set(match[1] || "", match[2] || ""); }
  }
  const paths = new Set([ "CMAKE_HOME_DIRECTORY", "CMAKE_CACHEFILE_DIR", "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_MAKE_PROGRAM" ]);
  const normalized = (/** @type {string} */ value) => platform === "win32" ? path.win32.normalize(value.replaceAll("/", "\\")).toLowerCase() : path.resolve(value);
  for (const [ key, value ] of expected) {
    const actual = values.get(key);
    if (actual === undefined) { throw new Error("Hermes CMake cache differs from its recorded plan: " + key); }
    if (paths.has(key) ? normalized(actual) !== normalized(value) : actual !== value) {
      throw new Error("Hermes CMake cache differs from its recorded plan: " + key);
    }
  }
}

/** Compile only SDK tools/libraries, retaining the original pinned Git identity for the
 * existing source consumer. Successful receipts do not imply MoM/runtime qualification.
 * @param {string} input @param {string} output @param {HermesTools} tools
 * @param {number} jobs @param {NodeJS.ProcessEnv} [environment] */
function buildNativeHermes(input, output, tools, jobs, environment = process.env) {
  if (environment["MOM_AOT_BUILD_ONLY"] !== "1") { throw new Error("Hermes SDK production requires MOM_AOT_BUILD_ONLY=1; no execution is implicit"); }
  if (existingEntry(output)) { throw new Error("Hermes SDK output must be new"); }
  const env = nativeSdkEnvironment(environment), sysroot = process.platform === "linux" ? requireLinuxSysroot(env) : null,
    plan = hermesSdkPlan(input, output, tools, jobs, process.platform, sysroot?.toolchain);
  const parent = fs.realpathSync(path.dirname(output)), source = fs.realpathSync(input);
  hermesSdkPlan(source, path.join(parent, path.basename(output)), tools, jobs, process.platform, sysroot?.toolchain);
  const recipe = sourceInputs(repo, [], hermesRecipeFiles(process.platform));
  const patches = plan.patches.map(file => path.join(repo, file));
  const fingerprints = Object.fromEntries([ ...Object.values(tools), ...patches ].map(file => [ file, fileHash(file) ]));
  /** @param {string} root @param {...string} args */
  const git = (root, ...args) => runChecked(tools.git, [ "-C", root, ...args ], { env, timeout: 60000, maxBuffer: 8 << 20 },
    "Pinned Hermes Git admission failed").stdout;
  checkBuild(git(source, "rev-parse", "--verify", hermesPins.revision + "^{commit}").trim() === hermesPins.revision &&
    !git(source, "ls-tree", "-r", "--format=%(objectmode)", hermesPins.revision).split(/\r?\n/).filter(Boolean).some(mode => ![ "100644", "100755" ].includes(mode)),
  "Hermes source revision or regular-file tree differs from the pinned SDK");

  const logs = path.join(output, "logs"), checkout = plan.source;
  fs.mkdirSync(output, { mode: 0o700 }); fs.mkdirSync(logs);
  /** @param {string[]} command @param {string} label */
  const run = (command, label) => {
    fs.writeFileSync(path.join(logs, label + ".json"), JSON.stringify(command) + "\n", { flag: "wx" });
    runLoggedCommand(command, path.join(logs, label + ".log"), output, env, 45 * 60 * 1000, 0, false,
      { missing: "Missing SDK stage command", failure: "Hermes SDK stage failed: " + label + "; inspect " + output });
  };
  run([ tools.git, "clone", "--no-checkout", "--no-hardlinks", "--dissociate", "--template=", "--", source, checkout ], "clone");
  run([ tools.git, "-C", checkout, "checkout", "--detach", hermesPins.revision ], "checkout");
  if (fs.existsSync(path.join(checkout, ".git/objects/info/alternates"))) { throw new Error("Hermes SDK must not borrow mutable source-repository objects"); }
  for (const [ index, patch ] of patches.entries()) {
    run([ tools.git, "-C", checkout, "apply", "--check", patch ], "patch-check-" + index);
    run([ tools.git, "-C", checkout, "apply", patch ], "patch-" + index);
  }
  if (fileHash(path.join(checkout, "lib/InternalJavaScript/01-Promise.js")) !== hermesPins.promiseSha256) { throw new Error("Hermes host-rejection patch differs from the shared controller SDK"); }
  const names = git(checkout, "ls-files", "-z");
  checkBuild(!git(checkout, "ls-files", "--others", "-z"), "Hermes source contains unknown files");
  const sources = hermesSourceFiles(checkout, names);

  const before = { pins: hermesPins, recipe, fingerprints, sources, configure: plan.configure, compile: plan.compile };
  writeJsonExclusive(path.join(output, "before.json"), before);
  console.log("[native-sdk] Configuring original Static Hermes"); run(plan.configure, "configure");
  console.log("[native-sdk] Building static runtime and source AOT compiler"); run(plan.compile, "compile");
  const cache = fs.readFileSync(path.join(plan.build, "CMakeCache.txt"), "utf8");
  for (const line of [ "HERMESVM_INTERNAL_JAVASCRIPT_NATIVE:BOOL=ON", "HERMESVM_ALLOW_JIT:STRING=0", "HERMES_ENABLE_NAPI:BOOL=OFF", "HERMES_BUILD_SHARED_JSI:BOOL=OFF", "CMAKE_BUILD_TYPE:STRING=Release" ]) {
    if (!cache.split(/\r?\n/).includes(line)) { throw new Error("Hermes native/static configuration drift: " + line); }
  }
  const artifacts = Object.fromEntries(Object.entries(plan.artifacts).map(([ name, file ]) => {
    if (name !== "compiler" && !isStaticArchive(file)) { throw new Error("Hermes runtime component is not a static archive: " + name); }
    return [ name, { path: file, sha256: fileHash(file), bytes: fs.statSync(file).size }];
  }));
  verifyHashes(fingerprints, "Hermes SDK tool/patch changed during compilation: ");
  verifySourceInputs({ files: sources, graph: {}}, { files: hermesSourceFiles(checkout, git(checkout, "ls-files", "-z")), graph: {}}, "Hermes SDK");
  verifySourceInputs(recipe, sourceInputs(repo, [], Object.keys(recipe.graph)), "Hermes SDK producer");
  const result = { version: 1, target: process.platform, pins: hermesPins, source: plan.source, build: plan.build,
    artifacts, fingerprints, sources, recipe, ...(sysroot ? { sysroot: linuxSysrootRecord(sysroot) } : {}),
    buildOnly: true, publicationQualified: false };
  writeJsonExclusive(path.join(output, "result.json"), result);
  console.log("[native-sdk] Built original static Hermes SDK; no MoM/VM/GPU execution or publication qualification.");
  return result;
}

module.exports = { hermesPins, hermesRecipeFiles, hermesSdkPlan, hermesSourceFiles, validateHermesCMakeCache, buildNativeHermes };
runCliMain(require.main === module, ([ source, output, git, cmake, cc, cxx, ninja, jobs = "2", ...extra ]) => {
  if (!source || !output || !git || !cmake || !cc || !cxx || !ninja || extra.length) { throw new Error("Usage: build-native-hermes.js /source /new/sdk /git /cmake /cc /cxx /ninja [jobs]"); }
  buildNativeHermes(source, output, { git, cmake, cc, cxx, ninja }, Number(jobs));
});
