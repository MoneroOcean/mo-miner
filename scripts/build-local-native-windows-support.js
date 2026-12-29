"use strict";

// Local Windows-only native support producers. Source acquisition stays with the caller;
// this adapter admits pinned inputs and reuses only outputs whose public receipts still match.
const fs = require("node:fs"), path = require("node:path"), { randomUUID } = require("node:crypto"),
  { spawnSync } = require("node:child_process"), { isDeepStrictEqual } = require("node:util");
const { isPlainFile, isPlainDirectory, existingEntry, checkCommand, checkBuild, hasExactBuildFields,
  requireBuildFields, requireBuildFields: exactRecord, admitMarkedWorkspace, buildPathsOverlap, fileHash,
  sourceInputs, readBuildJson, verifySourceInputs, verifyBuildDirectoryEntries, sha256Text, isSha256,
  isSha256: isHash, isUuid: isLocalBuildId, sameCanonicalPath, canonicalFile, canonicalFile: checkCanonicalFile,
  ensureCanonicalDirectory, freshCanonicalOutput, runChecked, absolutePath, writeJsonExclusive } =
  require("./build-source-inputs");
const io = require("./build-native-io"), openssl = require("./build-native-openssl"), hermes = require("./build-native-hermes"),
  core = require("./build-native-windows-core"), recipes = require("./build-local-native-windows-support-command"),
  { copyIo, copyHermes, hermesLibraries, hermesSelection, sslSelection, supportHandoff,
    copyWindowsControllerIntelRuntime, windowsControllerPackageInventory,
    windowsLocalControllerHandoffInputs } = recipes,
  { isStaticArchive } = require("./native-audit");
const repo = fs.realpathSync(path.resolve(__dirname, "..")), markerName = ".mom-native-windows-support.json", jobs = 2,
  runtimeCatalogPath = path.join(repo, "runtime/windows-intel-runtime.json"), runtimeCatalog = require("../runtime/windows-intel-runtime.json");

/** @typedef {{core:{nodeGyp:string,msbuild:string,dumpbin:string,python:string,compiler:string},
 * io:{cmake:string,cc:string,ninja:string},
 * openssl:{ar:string,cc:string,link:string,make:string,perl:string,rc:string,tar:string},
 * hermes:{git:string,cmake:string,cc:string,cxx:string,ninja:string}}} WindowsSupportTools */
/** @typedef {{workspace:string, sources:{libuv:string,zlib:string,openssl:string,hermes:string}, tools:WindowsSupportTools}} WindowsSupportOptions */

/** @param {string} file @param {string} label */
function regularFile(file, label) {
  canonicalFile(file, label, { caseInsensitive: process.platform === "win32", checkPath: absolutePath });
  return file;
}

/** @param {string} left @param {string} right @param {NodeJS.Platform} [platform] */
function samePath(left, right, platform = process.platform) { return sameCanonicalPath(left, right, platform === "win32"); }

/** @param {string} workspace @param {NodeJS.Platform} targetPlatform */
function windowsSupportPaths(workspace, targetPlatform = process.platform) {
  if (targetPlatform !== "win32" || !path.isAbsolute(workspace) || path.resolve(workspace) !== workspace || /[\r\n\0]/.test(workspace) ||
      buildPathsOverlap(workspace, repo)) { throw new Error("Windows support needs an explicit canonical native workspace outside the checkout"); }
  return { workspace, marker: path.join(workspace, markerName), artifacts: path.join(workspace, "artifacts"),
    io: path.join(workspace, "artifacts", "io"), openssl: path.join(workspace, "artifacts", "openssl"),
    hermes: path.join(workspace, "artifacts", "hermes"), coreRuns: path.join(workspace, "core-runs"), descriptors: path.join(workspace, "descriptors") };
}

/** Both transport and native admission use the CI role schema. Always construct
 * cache inputs in recipe order, independently of the input JSON's property order.
 * @param {Record<string,any>} tools @param {string} label
 * @param {(file:string,role:string,name:string)=>string} admit */
function selectSupportTools(tools, label, admit) {
  const selected = Object.fromEntries(Object.entries(recipes.toolKeys).map(([ role, names ]) => {
    const table = requireBuildFields(tools[role], names, label + " " + role + " tools");
    return [ role, Object.fromEntries(names.map(name => [ name, admit(table[name], role, name) ])) ];
  }));
  return /** @type {WindowsSupportTools} */ (selected);
}

/** @param {WindowsSupportTools} tools @param {NodeJS.Platform} targetPlatform */
function validateWindowsSupportTools(tools, targetPlatform) {
  checkBuild(hasExactBuildFields(tools, Object.keys(recipes.toolKeys)),
    "Windows support needs explicit Core, I/O, OpenSSL and Hermes tool tables");
  const selected = selectSupportTools(tools, "Windows", (file, role, name) => regularFile(file, "Windows " + role + " " + name)),
    { core: coreTools, io: ioTools, openssl: sslTools, hermes: hermesTools } = selected;
  checkBuild(![ coreTools.compiler, ioTools.cc, sslTools.cc, hermesTools.cc, hermesTools.cxx ].some(file => !samePath(file, ioTools.cc, targetPlatform)),
    "Windows support producers must use the one selected Intel 2026.2 compiler path");
  if (!/^icx-cl\.exe$/i.test(path.basename(ioTools.cc))) { throw new Error("Windows support requires the selected Intel icx-cl.exe frontend"); }
  if (targetPlatform !== "win32") { throw new Error("Windows support tools are valid only on a Windows host"); }
  return selected;
}

/** Read-only input/recipe/tool preflight and deterministic output identities. @param {WindowsSupportOptions} options
 * @param {{platform?:NodeJS.Platform,arch?:string,hash?:typeof fileHash,gitProbe?:(git:string,source:string)=>void,
 * compilerProbe?:(file:string)=>void,
 * runtimeEntries?:(cc:string)=>ReturnType<typeof recipes.windowsControllerIntelRuntimeEntries>}} [dependencies] */
function windowsSupportPlan(options, dependencies = {}) {
  const targetPlatform = dependencies.platform || process.platform, targetArch = dependencies.arch || process.arch,
    paths = windowsSupportPaths(options?.workspace || "", targetPlatform), hash = dependencies.hash || fileHash;
  checkBuild(targetArch === "x64" && options?.sources && hasExactBuildFields(options.sources, [ "hermes", "libuv", "openssl", "zlib" ]),
    "Windows support requires x64 plus exact pinned source paths");
  const tools = validateWindowsSupportTools(options.tools, targetPlatform), sources = {
    libuv: regularFile(options.sources.libuv, "Pinned libuv archive"), zlib: regularFile(options.sources.zlib, "Pinned zlib archive"),
    openssl: regularFile(options.sources.openssl, "Pinned OpenSSL archive"), hermes: options.sources.hermes,
  };
  checkBuild(path.isAbsolute(sources.hermes) && !/[\r\n\0]/.test(sources.hermes) && existingEntry(sources.hermes)?.isDirectory() &&
    !fs.lstatSync(sources.hermes).isSymbolicLink() && samePath(fs.realpathSync(sources.hermes), sources.hermes),
  "Pinned Hermes source must be a canonical bare Git directory");
  const hashes = { libuv: hash(sources.libuv), zlib: hash(sources.zlib), openssl: hash(sources.openssl) };
  checkBuild(hashes.libuv === io.ioPins.libuv.sha256 && hashes.zlib === io.ioPins.zlib.sha256 && hashes.openssl === openssl.opensslPin.sha256,
    "Windows support source archives differ from the pinned original releases");
  const catalogFile = readBuildJson(runtimeCatalogPath), catalogRecipe = sourceInputs(repo, [], [ "runtime/windows-intel-runtime.json" ]);
  if (!isDeepStrictEqual(catalogFile, runtimeCatalog) || runtimeCatalog.compiler?.version !== "2026.2" ||
      hash(tools.io.cc) !== runtimeCatalog.compiler.sha256) { throw new Error("Intel compiler differs from the current pinned Windows runtime catalog"); }
  (dependencies.compilerProbe || probeIntelCompiler)(tools.io.cc);
  const runtimeEntries = (dependencies.runtimeEntries || recipes.windowsControllerIntelRuntimeEntries)(tools.io.cc);
  if (!runtimeEntries.length) { throw new Error("Pinned Intel 2026.2 runtime catalog is empty"); }
  for (const entry of runtimeEntries) {
    regularFile(entry.source, "Pinned Intel runtime " + entry.path);
    const stat = fs.statSync(entry.source);
    if (stat.size !== entry.bytes || hash(entry.source) !== entry.sha256 ||
        entry.kind === "library" && !isStaticArchive(entry.source)) { throw new Error("Intel runtime input differs from its selected pin: " + entry.path); }
  }
  const probe = dependencies.gitProbe || probeHermesGit;
  probe(tools.hermes.git, sources.hermes);
  const ioRecipe = sourceInputs(repo, [], io.ioRecipeFiles), opensslRecipe = openssl.opensslBuildRecipe(),
    { ioTools, sslTools } = recipes.ioFingerprints(tools.io, tools.openssl, hash),
    hermesPlan = hermes.hermesSdkPlan(sources.hermes, path.join(paths.hermes, "pending"), tools.hermes, jobs, "win32"),
    { producerRecipe: hermesRecipe, fingerprints: hermesTools } =
      recipes.hermesEvidence(hermesPlan, tools.hermes, hash);
  /** @param {unknown} values @param {unknown} recipe @param {unknown} inputs */
  const fingerprint = (values, recipe, inputs) => sha256Text(JSON.stringify({ version: 1, inputs, tools: values, recipe })),
    ioKey = fingerprint(ioTools, ioRecipe, { jobs, libuv: { path: sources.libuv, sha256: hashes.libuv }, zlib: { path: sources.zlib, sha256: hashes.zlib }}),
    sslConfig = { version: 1, jobs, tools: tools.openssl },
    sslKey = fingerprint(sslTools, opensslRecipe, { archive: { path: sources.openssl, sha256: hashes.openssl }, config: sslConfig }),
    hermesKey = fingerprint(hermesTools, hermesRecipe, { jobs, path: sources.hermes, revision: hermes.hermesPins.revision,
      runtimeCatalog: { path: runtimeCatalogPath, sha256: hash(runtimeCatalogPath) },
      runtime: runtimeEntries.map(entry => ({ kind: entry.kind, source: entry.source, selected: entry.path, bytes: entry.bytes, sha256: entry.sha256,
        ...(entry.kind === "library" ? { name: entry.name } : {}) })) });
  return { paths, sources, hashes, tools, recipes: { io: ioRecipe, openssl: opensslRecipe, hermes: hermesRecipe },
    io: { output: path.join(paths.io, ioKey), key: ioKey, tools: ioTools },
    openssl: { output: path.join(paths.openssl, sslKey), key: sslKey, tools: sslTools, config: sslConfig },
    hermes: { output: path.join(paths.hermes, hermesKey), key: hermesKey, tools: hermesTools, runtimeEntries, runtimeCatalog: catalogRecipe },
    selected: { io: [ "include", "lib", "result.json" ], openssl: [ "include", "lib/libcrypto.lib", "lib/libssl.lib", "source/LICENSE.txt", "result.json" ],
      hermes: [ ...recipes.hermesSelection ]}};
}

/** @param {string} git @param {string} source */
function probeHermesGit(git, source) {
  /** @param {string[]} args */
  const run = args => runChecked(git, args, { timeout: 60000, maxBuffer: 8 << 20, windowsHide: true }, "Pinned Hermes Git preflight failed").stdout || "";
  checkBuild(run([ "-C", source, "remote", "get-url", "origin" ]).trim() === require("./pins").selectPin("git", "hermes").url &&
    run([ "-C", source, "rev-parse", "--verify", hermes.hermesPins.revision + "^{commit}" ]).trim() === hermes.hermesPins.revision &&
    !run([ "-C", source, "ls-tree", "-r", "--format=%(objectmode)", hermes.hermesPins.revision ]).split(/\r?\n/).filter(Boolean).some(mode => ![ "100644", "100755" ].includes(mode)),
  "Hermes source is not the pinned regular-file Git revision");
}

/** Reuse Core's Intel frontend/target parser and require the pinned compiler family. @param {string} file */
function probeIntelCompiler(file) {
  const result = runChecked(file, [ "--version" ], { timeout: 30000, maxBuffer: 1 << 20, windowsHide: true }, "Pinned Intel Windows compiler preflight failed"),
    identity = core.intelCoreCompilerVersion([ result.stdout, result.stderr ].filter(value => typeof value === "string").join(""));
  checkBuild(/^2026\.2(?:\.|$)/.test(identity.version), "Windows support requires Intel oneAPI compiler 2026.2");
}

/** Create only a marked workspace under an existing canonical parent; never adopt arbitrary data.
 * @param {string} workspace @param {NodeJS.Platform} [targetPlatform] */
function admitWindowsSupportWorkspace(workspace, targetPlatform = process.platform) {
  const paths = windowsSupportPaths(workspace, targetPlatform);
  admitMarkedWorkspace(workspace, markerName, { version: 1, checkout: repo }, "Windows support workspace",
    { caseInsensitive: targetPlatform === "win32" });
  return paths;
}

/** @param {string} directory */
function ensureDirectory(directory) {
  ensureCanonicalDirectory(directory, "Windows support cache path", { create: true, caseInsensitive: process.platform === "win32" });
}

/** @param {string} directory */
function existingOutputDirectory(directory) {
  ensureCanonicalDirectory(directory, "Windows support cache output", { caseInsensitive: process.platform === "win32" });
}

/** @param {string} parent @param {string} current @param {RegExp} pattern @param {string} label */
function managedCandidates(parent, current, pattern, label) {
  return fs.readdirSync(parent, { withFileTypes: true }).filter(entry => pattern.test(entry.name)).map(entry => {
    const root = path.join(parent, entry.name);
    checkBuild(isPlainDirectory(entry) && samePath(fs.realpathSync(root), root), label + " is unsafe: " + root);
    return { root, name: entry.name, current: samePath(root, current) };
  });
}

/** Enumerate only this adapter's direct content-addressed output roots. Rows that are not current
 * are retired by retireManagedOutputs() once the support build and its export succeed.
 * @param {string} parent @param {string} current */
function managedOutputCandidates(parent, current) {
  return managedCandidates(parent, current, /^[a-f0-9]{64}$/, "Windows support content-addressed output")
    .map(({ root, name, current: isCurrent }) => ({ root, key: name, current: isCurrent }));
}

/** @param {string} parent @param {string} current */
function managedCoreCandidates(parent, current) {
  return managedCandidates(parent, current, /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i, "Windows Core output candidate")
    .map(({ root, current: isCurrent }) => ({ root, receipt: path.join(root, "inputs.json"), current: isCurrent }));
}

/** Delete every non-current support output and Core run and return the deleted rows. Outputs are
 * content-addressed and Core runs are keyed by cache state, so a later build never reads an older
 * root again; builds of one checkout are serialized by the Engineering build lock. Each root is
 * re-checked just before removal, and rmSync unlinks nested links instead of following them.
 * @param {Record<"core"|"hermes"|"io"|"openssl", {root:string,current:boolean}[]>} candidates */
function retireManagedOutputs(candidates) {
  const retired = Object.fromEntries(Object.entries(candidates).map(([ kind, rows ]) => [ kind, rows.filter(row => !row.current) ]));
  for (const row of Object.values(retired).flat()) {
    existingOutputDirectory(row.root);
    fs.rmSync(row.root, { recursive: true });
  }
  return /** @type {typeof candidates} */ (retired);
}

/** Re-admit a content-addressed I/O output against this exact source/tool/recipe identity. @param {any} plan @param {any} deps */
function admitIoOutput(plan, deps = {}) {
  const admitted = (deps.admitIo || io.nativeIoInputs)(plan.io.output, "win32"), receipt = (deps.readJson || readBuildJson)(admitted.receipt),
    expectedInputs = { [plan.sources.libuv]: io.ioPins.libuv.sha256, [plan.sources.zlib]: io.ioPins.zlib.sha256 };
  checkBuild(isDeepStrictEqual(receipt.inputs, expectedInputs) && isDeepStrictEqual(receipt.fingerprints, plan.io.tools) &&
    isDeepStrictEqual(receipt.recipe, plan.recipes.io) && receipt.target === "win32" && receipt.publicationQualified === false,
  "Cached Windows I/O SDK no longer binds the current inputs and recipe");
  return admitted;
}

/** Re-admit a content-addressed OpenSSL output. @param {any} plan @param {any} deps */
function admitOpenSslOutput(plan, deps = {}) {
  const admitted = (deps.admitOpenSsl || openssl.nativeOpenSslInputs)(plan.openssl.output, "win32"), receipt = (deps.readJson || readBuildJson)(admitted.receipt),
    configHash = sha256Text(JSON.stringify(plan.openssl.config));
  checkBuild(receipt.archive?.path === plan.sources.openssl && receipt.archive?.sha256 === plan.hashes.openssl && receipt.config?.sha256 === configHash &&
    isDeepStrictEqual(receipt.tools, plan.openssl.tools) && isDeepStrictEqual(receipt.recipe, plan.recipes.openssl) && receipt.publicationQualified === false,
  "Cached Windows OpenSSL SDK no longer binds the current archive, tools and recipe");
  return admitted;
}

/** Re-admit a Hermes output using its maintained public plan/source validators. @param {any} plan @param {any} deps */
function admitHermesOutput(plan, deps = {}) {
  const readJson = deps.readJson || readBuildJson, output = plan.hermes.output,
    buildPlan = hermes.hermesSdkPlan(plan.sources.hermes, output, plan.tools.hermes, jobs, "win32"),
    result = readJson(path.join(output, "result.json")), before = readJson(path.join(output, "before.json")),
    currentRecipe = plan.recipes.hermes, currentTools = plan.hermes.tools;
  checkBuild(recipes.matchesHermes(buildPlan, result, before, currentRecipe, currentTools),
    "Cached Windows Hermes SDK no longer binds the current source, tools and recipe");
  /** @param {string[]} args */
  const git = args => {
    const execute = deps.gitCommand || (/** @param {string} tool @param {string[]} argv */
        (tool, argv) => spawnSync(tool, argv,
          { encoding: "utf8", timeout: 60000, maxBuffer: 8 << 20, windowsHide: true })),
      run = execute(plan.tools.hermes.git, args);
    checkCommand(run, "Cached Hermes source Git admission failed");
    return run.stdout || "";
  };
  checkBuild(git([ "-C", buildPlan.source, "rev-parse", "HEAD" ]).trim() === hermes.hermesPins.revision,
    "Cached Hermes source is not checked out at the pinned revision");
  const currentSources = hermes.hermesSourceFiles(buildPlan.source, git([ "-C", buildPlan.source, "ls-files", "-z" ]));
  if (git([ "-C", buildPlan.source, "ls-files", "--others", "-z" ])) { throw new Error("Cached Hermes source has untracked files"); }
  verifySourceInputs({ files: result.sources, graph: {}}, { files: currentSources, graph: {}}, "Cached Windows Hermes SDK");
  hermes.validateHermesCMakeCache(buildPlan, "win32");
  recipes.verifyHermesArtifacts(buildPlan.artifacts, result.artifacts, "Cached Hermes artifact is invalid: ",
    deps.hash);
  return { root: output, receipt: path.join(output, "result.json"), before: path.join(output, "before.json"), result };
}

/** Select at most one published run for the current MSBuild cache. Check every candidate
 * before resolving duplicates so an incomplete receipt still fails closed.
 * @param {string} parent @param {string} prospective
 * @param {ReturnType<typeof core.windowsCoreCurrentCacheAdmission>|undefined} state @param {(file:string)=>any} readJson */
function cachedCoreOutput(parent, prospective, state, readJson) {
  if (state?.reusable !== true || !isSha256(state.descriptorSha256) ||
      !isSha256(state.stateSha256) || !isSha256(state.archiveSha256)) { return undefined; }
  let match, duplicate = false;
  for (const { root, receipt: file } of managedCoreCandidates(parent, prospective)) {
    const before = existingEntry(file);
    if (!before || !isPlainFile(before) || before.nlink !== 1 || before.size < 1 || before.size > (8 << 20)) {
      throw new Error("Windows Core output candidate receipt is missing, aliased, unsafe, or excessive: " + file);
    }
    const sha256 = fileHash(file), receipt = readJson(file), after = existingEntry(file);
    checkBuild(after && isPlainFile(after) && after.nlink === 1 && before.dev === after.dev && before.ino === after.ino &&
      before.size === after.size && before.mtimeMs === after.mtimeMs && before.ctimeMs === after.ctimeMs && fileHash(file) === sha256,
    "Windows Core output candidate receipt changed during admission: " + file);
    checkBuild(receipt && typeof receipt === "object" && !Array.isArray(receipt) &&
      /^[a-f0-9]{64}$/i.test(receipt.descriptorSha256 || "") &&
      /^[a-f0-9]{64}$/i.test(receipt.incremental?.stateSha256 || ""),
    "Windows Core output candidate has an incomplete producer receipt: " + root);
    if (receipt.descriptorSha256 === state.descriptorSha256 && receipt.incremental.stateSha256 === state.stateSha256) {
      duplicate = Boolean(match);
      match = { root, receipt, receiptFile: file, receiptSha256: sha256 };
    }
  }
  if (duplicate) { throw new Error("Multiple Windows Core outputs claim the current cache state"); }
  if (!match) { return undefined; }
  const archive = path.join(match.root, "cpu-core.lib"), archiveSha256 = state.archiveSha256;
  checkBuild(match.receipt.archive?.path === archive && match.receipt.archive?.sha256 === archiveSha256 &&
    match.receipt.objectSha256 === archiveSha256,
  "Windows Core output receipt does not match the current cache archive");
  return { ...match, archive, archiveSha256 };
}

/** Produce/reuse only selected native support; Core delegates incremental work to its public MSBuild cache. @param {WindowsSupportOptions} options
 * @param {{platform?:NodeJS.Platform,arch?:string,hash?:typeof fileHash,gitProbe?:(git:string,source:string)=>void,gitCommand?:(git:string,args:string[])=>any,
 * buildIo?:(archives:any,output:string,tools:any,jobs:number,env:NodeJS.ProcessEnv)=>unknown,
 * buildOpenSsl?:(archive:string,output:string,config:any,env:NodeJS.ProcessEnv)=>unknown,
 * buildHermes?:(source:string,output:string,tools:any,jobs:number,env:NodeJS.ProcessEnv)=>unknown,
 * buildCore?:(descriptor:string,output:string,env:NodeJS.ProcessEnv)=>any,
 * currentCoreAdmission?:(descriptor:string,prospectiveOutput:string,env:NodeJS.ProcessEnv)=>any,
 * admitIo?:(output:string,platform:string)=>any,admitOpenSsl?:(output:string,platform:string)=>any,readJson?:(file:string)=>any,
 * auditCore?:(state:any)=>any,compilerProbe?:(file:string)=>void,
 * runtimeEntries?:(cc:string)=>ReturnType<typeof recipes.windowsControllerIntelRuntimeEntries>,
 * environment?:NodeJS.ProcessEnv,id?:()=>string}} [dependencies] */
function buildLocalNativeWindowsSupport(options, dependencies = {}) {
  const inputEnv = dependencies.environment || process.env;
  const plan = windowsSupportPlan(options, dependencies), paths = admitWindowsSupportWorkspace(plan.paths.workspace, dependencies.platform || process.platform),
    env = { ...inputEnv, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: String(jobs), OMP_NUM_THREADS: String(jobs) };
  for (const directory of [ paths.artifacts, paths.io, paths.openssl, paths.hermes, paths.coreRuns, paths.descriptors ]) { ensureDirectory(directory); }
  /** @param {string} output @param {() => unknown} build @param {() => any} admit */
  const obtain = (output, build, admit) => {
    const stat = existingEntry(output);
    if (stat) { existingOutputDirectory(output); return { value: admit(), reused: true }; }
    build();
    return { value: admit(), reused: false };
  };
  const ioResult = obtain(plan.io.output,
      () => (dependencies.buildIo || io.buildNativeIo)({ libuv: plan.sources.libuv, zlib: plan.sources.zlib }, plan.io.output, plan.tools.io, jobs, env),
      () => admitIoOutput(plan, dependencies)), sslResult = obtain(plan.openssl.output,
      () => (dependencies.buildOpenSsl || openssl.buildNativeOpenSsl)(plan.sources.openssl, plan.openssl.output, plan.openssl.config, env),
      () => admitOpenSslOutput(plan, dependencies)), hermesResult = obtain(plan.hermes.output,
      () => (dependencies.buildHermes || hermes.buildNativeHermes)(plan.sources.hermes, plan.hermes.output, plan.tools.hermes, jobs, env),
      () => admitHermesOutput(plan, dependencies)),
    ioSdk = ioResult.value, sslSdk = sslResult.value, hermesSdk = hermesResult.value;
  const id = dependencies.id || randomUUID, runId = id();
  checkBuild(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(runId),
    "Windows Core output identity must be a UUID");
  const prospectiveCoreOutput = path.join(paths.coreRuns, runId),
    descriptorValue = core.validateWindowsCoreDescriptor({ ...plan.tools.core, version: 1, libuvInclude: ioSdk.include }),
    descriptorKey = sha256Text(JSON.stringify(descriptorValue)), descriptor = path.join(paths.descriptors, descriptorKey + ".json");
  if (existingEntry(descriptor)) {
    const stat = fs.lstatSync(descriptor);
    checkBuild(isPlainFile(stat) && samePath(fs.realpathSync(descriptor), descriptor) &&
      isDeepStrictEqual((dependencies.readJson || readBuildJson)(descriptor), descriptorValue),
    "Windows Core descriptor path is occupied by different or unsafe inputs");
  } else { writeJsonExclusive(descriptor, descriptorValue, 0o600); }
  if (existingEntry(prospectiveCoreOutput)) { throw new Error("Windows Core output identity is already occupied"); }
  const readJson = dependencies.readJson || readBuildJson,
    auditCore = dependencies.auditCore || recipes.auditWindowsNativeCoreOutput,
    forceCoreBuild = inputEnv["MOM_FORCE_REBUILD"] === "1" || inputEnv["MOM_NATIVE_CACHE"] === "0",
    currentAdmission = dependencies.currentCoreAdmission || core.windowsCoreCurrentCacheAdmission;
  const before = forceCoreBuild ? undefined : currentAdmission(descriptor, prospectiveCoreOutput, env),
    cached = cachedCoreOutput(paths.coreRuns, prospectiveCoreOutput, before, readJson),
    coreOutput = cached?.root ?? prospectiveCoreOutput,
    coreReceipt = cached ? cached.receipt : (dependencies.buildCore || core.buildNativeWindowsCore)(descriptor, coreOutput, env),
    coreAdmitted = auditCore({ output: coreOutput, include: ioSdk.include });
  if (cached) {
    const { archive, archiveSha256, receiptFile, receiptSha256 } = cached,
      unchanged = () => fileHash(archive) === archiveSha256 && fileHash(receiptFile) === receiptSha256;
    checkBuild(coreAdmitted.archive === archive && coreAdmitted.receiptFile === receiptFile && coreAdmitted.archiveSha256 === archiveSha256 &&
      coreAdmitted.receiptSha256 === receiptSha256 && unchanged(),
    "Windows Core cached output changed during public receipt admission");
    const after = currentAdmission(descriptor, prospectiveCoreOutput, env);
    checkBuild(after?.reusable === true && after.descriptorSha256 === before.descriptorSha256 && after.stateSha256 === before.stateSha256 &&
      after.archiveSha256 === before.archiveSha256,
    "Windows Core cache changed during local output admission");
    if (!unchanged()) { throw new Error("Windows Core cached output changed during cache re-admission"); }
  }
  const runtimeLibraries = Object.fromEntries(plan.hermes.runtimeEntries.filter(row => row.kind === "library").map(row => [ row.name, row.source ])),
    runtimeLicenses = Object.fromEntries(plan.hermes.runtimeEntries.filter(row => row.kind === "license").map(row => [ row.path, row.source ])),
    runtimeRoot = path.dirname(Object.values(runtimeLibraries)[0] || "");
  checkBuild(Object.keys(runtimeLibraries).length, "Pinned Intel runtime has no selected static libraries");
  verifySourceInputs(plan.hermes.runtimeCatalog, sourceInputs(repo, [], [ "runtime/windows-intel-runtime.json" ]), "Windows runtime catalog");
  if ((dependencies.hash || fileHash)(plan.tools.io.cc) !== runtimeCatalog.compiler.sha256) { throw new Error("Intel compiler changed during Windows support production"); }
  for (const entry of plan.hermes.runtimeEntries) {
    const stat = existingEntry(entry.source);
    if (!stat || !isPlainFile(stat) || stat.size !== entry.bytes || (dependencies.hash || fileHash)(entry.source) !== entry.sha256) {
      throw new Error("Pinned Intel runtime changed during Windows support production: " + entry.path);
    }
  }
  return { workspace: paths.workspace, reused: { io: ioResult.reused, openssl: sslResult.reused, hermes: hermesResult.reused, core: Boolean(cached) },
    core: { output: coreOutput, archive: coreAdmitted.archive, receipt: coreAdmitted.receiptFile, admitted: coreAdmitted, producerReceipt: coreReceipt },
    io: { root: plan.io.output, ...ioSdk, selected: plan.selected.io },
    openssl: { root: plan.openssl.output, ...sslSdk, selected: plan.selected.openssl },
    hermes: { root: plan.hermes.output, ...hermesSdk,
      hermes: { source: hermesSdk.result.source, build: hermesSdk.result.build, license: path.join(hermesSdk.result.source, "LICENSE") },
      intelRuntime: { libRoot: runtimeRoot, libraries: runtimeLibraries, licenses: runtimeLicenses },
      runtimeEntries: plan.hermes.runtimeEntries, selected: plan.selected.hermes.map(name => path.join(plan.hermes.output, ...name.split("/"))) },
    coreCache: coreReceipt.incremental, managedOutputCandidates: {
      io: managedOutputCandidates(paths.io, plan.io.output), openssl: managedOutputCandidates(paths.openssl, plan.openssl.output),
      hermes: managedOutputCandidates(paths.hermes, plan.hermes.output), core: managedCoreCandidates(paths.coreRuns, coreOutput) }, plan };
}

const exportMarker = ".mom-native-windows-support-export.json", exportMarkerValue = { version: 1, format: "mom-native-windows-support-export-cache-v1", checkout: repo },
  exportRecipeFiles = [ "scripts/build-local-native-windows-support.js", "scripts/build-native-windows-core.js", "scripts/build-local-native-windows-support-command.js", "scripts/build-source-inputs.js", "scripts/build-native-io.js",
    "scripts/build-native-openssl.js",
    "scripts/build-native-hermes.js", "scripts/fetch-native-sdk-sources.js", "scripts/native-audit.js", "runtime/windows-intel-runtime.json" ],
  planRoles = /** @type {const} */ ([ "io", "openssl", "hermes" ]),
  sourceReceiptKeys = [ "hermesFetch", "hermesRoots", "ioFetch", "opensslFetch" ], maxExportGenerations = 128;
/** @typedef {{files:Array<{path:string,bytes:number,sha256:string}>,bytes:number}} WindowsControllerFileLedger */

/** @param {string} root @param {string[]} protectedPaths */
function freshRoot(root, protectedPaths) {
  return freshCanonicalOutput(root, "Windows support export root", [ repo, ...protectedPaths ],
    { caseInsensitive: process.platform === "win32" });
}

/** The copier rechecks the compiler alongside the libraries and licenses.
 * The plan fingerprints the compiler separately as a Hermes build tool.
 * @param {ReturnType<typeof windowsSupportPlan>} plan
 * @param {ReturnType<typeof copyWindowsControllerIntelRuntime>["sourceFiles"]} sources */
function verifyIntelRuntimeSources(plan, sources) {
  const cc = plan.tools.hermes.cc, planned = [{ path: cc, sha256: plan.hermes.tools[cc] },
    ...plan.hermes.runtimeEntries.map(entry => ({ path: entry.source, sha256: entry.sha256 })) ];
  checkBuild(isDeepStrictEqual(planned.sort((a, b) => a.path.localeCompare(b.path)),
    [ ...sources ].sort((a, b) => a.path.localeCompare(b.path))),
  "Windows Intel runtime selection differs from the admitted support plan");
}

/** @param {any} support @param {any} options */
function exportLocalWindowsSupport(support, options) {
  checkBuild(support?.plan && options && isLocalBuildId(options.localBuildId) &&
    options.roots && hasExactBuildFields(options.roots, [ "hermes", "io" ]) &&
    options.sourceReceipts && hasExactBuildFields(options.sourceReceipts, sourceReceiptKeys),
  "Windows support export needs the finished producer result, UUID, role roots and original source receipts");
  const plan = support.plan, io = support.io, ssl = support.openssl, hermes = support.hermes;
  if (io?.root !== plan.io?.output || ssl?.root !== plan.openssl?.output || hermes?.root !== plan.hermes?.output ||
      io.receipt !== path.join(plan.io.output, "result.json") || ssl.receipt !== path.join(plan.openssl.output, "result.json") ||
      hermes.receipt !== path.join(plan.hermes.output, "result.json") || hermes.before !== path.join(plan.hermes.output, "before.json") ||
      !isDeepStrictEqual(hermes.result, readBuildJson(hermes.receipt))) { throw new Error("Support result no longer matches its admitted roots or Hermes receipt"); }
  const plannedRuntime = plan.hermes.runtimeEntries || [], admittedRuntime = hermes.runtimeEntries || [];
  checkBuild(isDeepStrictEqual(plan.selected.hermes, hermesSelection) &&
    Array.isArray(plannedRuntime) && Array.isArray(admittedRuntime) && isDeepStrictEqual(plannedRuntime, admittedRuntime),
  "Hermes support plan differs from the selected controller handoff layout");
  const sourceFiles = Object.values(options.sourceReceipts).map((file, index) => regularFile(file, "Original source receipt " + index)),
    supportFiles = [ io.receipt, ssl.receipt, hermes.receipt, hermes.before ],
    protectedPaths = [ ...supportFiles, ...sourceFiles, plan.sources.libuv, plan.sources.zlib, plan.sources.openssl, plan.sources.hermes,
      plan.io.output, plan.openssl.output, plan.hermes.output ],
    roots = { io: freshRoot(options.roots.io, protectedPaths),
      hermes: freshRoot(options.roots.hermes, protectedPaths) };
  if (buildPathsOverlap(roots.io, roots.hermes)) { throw new Error("I/O and Hermes export roots must be distinct"); }

  const unchanged = new Map();
  /** @param {string} file @param {string} [expected] */
  const admitFile = (file, expected) => {
    regularFile(file, "Admitted support input");
    const actual = fileHash(file);
    if (expected && actual !== expected) { throw new Error("Admitted support input changed: " + file); }
    const previous = unchanged.get(file);
    if (previous && previous !== actual) { throw new Error("Support input changed during export: " + file); }
    unchanged.set(file, actual); return actual;
  };
  for (const [ file, sha ] of Object.entries(io.artifacts || {}).map(([ relative, sha ]) => [ path.join(io.root, ...relative.split("/")), sha ])) { admitFile(file, sha); }
  for (const [ file, sha ] of Object.entries(ssl.files || {})) { admitFile(file, sha); }
  const artifactTails = /** @type {Record<string,string>} */ ({ ...hermesLibraries,
    compiler: "build/bin/shermes.exe", public: "build/public/hermes/Public/hermesPublic.lib" });
  for (const [ name, row ] of Object.entries(hermes.result.artifacts || {})) {
    const artifactPath = artifactTails[name];
    if (!artifactPath) { throw new Error("Hermes admission contains an unknown artifact: " + name); }
    const source = path.join(plan.hermes.output, ...artifactPath.split("/"));
    admitFile(source, row.sha256);
    if (!Number.isSafeInteger(row.bytes) || fs.statSync(source).size !== row.bytes) { throw new Error("Hermes admitted artifact size changed: " + name); }
  }
  for (const [ relative, sha ] of Object.entries(hermes.result.sources || {})) { admitFile(path.join(plan.hermes.output, "source", ...relative.split("/")), sha); }
  for (const file of [ ...supportFiles, ...sourceFiles ]) { admitFile(file); }
  checkBuild(fileHash(io.receipt) === support.io.receiptSha256 && fileHash(ssl.receipt) === support.openssl.receiptSha256,
    "Support producer receipt changed after admission");

  fs.mkdirSync(roots.io, { mode: 0o700 }); fs.mkdirSync(roots.hermes, { mode: 0o700 });
  const ioLedger = /** @type {WindowsControllerFileLedger} */ ({ files: [], bytes: 0 }),
    hermesLedger = /** @type {WindowsControllerFileLedger} */ ({ files: [], bytes: 0 }),
    { ioFetch, opensslFetch, hermesFetch, hermesRoots } = options.sourceReceipts;
  copyIo(roots.io, io, ssl, ioFetch, opensslFetch, ioLedger);
  const sslReceipt = readBuildJson(ssl.receipt), config = plan.openssl.config,
    toolsRecord = { version: config.version, jobs: config.jobs, tools: config.tools }, toolsBytes = JSON.stringify(toolsRecord),
    toolsSha256 = sha256Text(toolsBytes);
  if (sslReceipt.config?.sha256 !== toolsSha256) { throw new Error("OpenSSL descriptor does not match its unchanged producer receipt"); }
  fs.writeFileSync(path.join(roots.io, "openssl-sdk/producer-tools.json"), toolsBytes, { flag: "wx", mode: 0o600 });
  copyHermes(roots.hermes, plan.hermes.output, hermesFetch, hermesRoots, hermesLedger);
  let intelRuntime;
  if (hermes.runtimeEntries?.length) {
    const runtime = copyWindowsControllerIntelRuntime(plan.tools.hermes.cc, roots.hermes, hermesLedger);
    verifyIntelRuntimeSources(plan, runtime.sourceFiles);
    intelRuntime = runtime.record;
  }

  const ioResult = finish("io", roots.io, options.localBuildId, ioLedger),
    hermesResult = finish("hermes", roots.hermes, options.localBuildId, hermesLedger, intelRuntime);
  for (const [ file, sha ] of unchanged) { if (fileHash(file) !== sha) { throw new Error("Original support/source receipt changed during export: " + file); } }
  return { localBuildId: options.localBuildId, io: ioResult, hermes: hermesResult };
}

/** @param {"io"|"hermes"} kind @param {string} root @param {string} localBuildId
 * @param {WindowsControllerFileLedger} ledger @param {unknown} [runtime] */
function finish(kind, root, localBuildId, ledger, runtime) {
  const hash = (/** @type {string} */ file) => fileHash(path.join(root, file)),
    packageState = windowsControllerPackageInventory(root, "native-windows-controller-" + kind),
    record = kind === "io" ? supportHandoff(kind, hash("io-sdk/result.json"), hash("openssl-sdk/result.json"),
      hash("provenance/io-fetch.json"), hash("provenance/openssl-fetch.json")) :
      supportHandoff(kind, hash("hermes/result.json"), hash("hermes/before.json"), hash("provenance/hermes-fetch.json"),
        hash("provenance/hermes-roots.json"), runtime),
    handoff = { ...record, localBuildId, files: packageState.files };
  if (ledger.bytes > (512 << 20) || packageState.bytes > (512 << 20)) { throw new Error("Windows selected support export exceeds its 512 MiB bound"); }
  writeJsonExclusive(path.join(root, "handoff.json"), handoff, 0o600);
  const handoffSha256 = fileHash(path.join(root, "handoff.json")), admitted = windowsLocalControllerHandoffInputs(root, { kind, localBuildId, handoffSha256 });
  return { root, handoff: path.join(root, "handoff.json"), handoffSha256, files: packageState.files.length, bytes: packageState.bytes, admitted };
}

/** @param {unknown} value @param {readonly string[]} keys @param {string} label */
function exactHashes(value, keys, label) {
  const record = exactRecord(value, keys, label);
  if (Object.values(record).some(hash => !isHash(hash))) { throw new Error(label + " contains an invalid SHA-256"); }
  return /** @type {Record<string, string>} */ (record);
}

/** @param {string} directory @param {string} label */
function canonicalDirectory(directory, label) {
  ensureCanonicalDirectory(directory, label, { caseInsensitive: process.platform === "win32" });
  return directory;
}

/** @param {string} file @param {string} label @param {number} [maximum] */
function canonicalRecordFile(file, label, maximum = 1 << 20) {
  return checkCanonicalFile(file, label, { maxBytes: maximum, singleLink: true, caseInsensitive: process.platform === "win32" });
}

/** @param {string} workspace @param {any} support @param {Record<string,string>} receipts */
function checkExportWorkspacePath(workspace, support, receipts) {
  const plan = support.plan, protectedPaths = [ repo, support.workspace, plan.sources.libuv, plan.sources.zlib, plan.sources.openssl, plan.sources.hermes,
    plan.io.output, plan.openssl.output, plan.hermes.output, ...Object.values(receipts) ];
  checkBuild(typeof workspace === "string" && path.isAbsolute(workspace) && path.resolve(workspace) === workspace && !/[\r\n\0]/.test(workspace) &&
    !protectedPaths.some(file => typeof file !== "string" || buildPathsOverlap(workspace, file)),
  "Windows support export cache must be canonical and outside the checkout, producers and source receipts");
  const parent = path.dirname(workspace);
  canonicalDirectory(parent, "Windows support export cache parent");
  const stat = existingEntry(workspace);
  checkBuild(!stat || (isPlainDirectory(stat) && samePath(fs.realpathSync(workspace), workspace)),
    "Windows support export cache must be a canonical directory");
}

/** @param {any} support @param {Record<string,string>} sourceReceipts
 * @param {{planSupport?:typeof windowsSupportPlan,admitIo?:typeof admitIoOutput,
 * admitOpenSsl?:typeof admitOpenSslOutput,admitHermes?:typeof admitHermesOutput,
 * ioAdmission?:Parameters<typeof admitIoOutput>[1],openSslAdmission?:Parameters<typeof admitOpenSslOutput>[1],
 * hermesAdmission?:Parameters<typeof admitHermesOutput>[1]}} dependencies */
function admitCurrentSupport(support, sourceReceipts, dependencies = {}) {
  if (!support || typeof support !== "object" || !support.plan || typeof support.workspace !== "string" ||
      !support.plan.sources || !support.plan.tools) { throw new Error("Local Windows export needs the current Windows support producer result"); }
  const plan = (dependencies.planSupport || windowsSupportPlan)({ workspace: support.workspace, sources: support.plan.sources, tools: support.plan.tools });
  if (!isDeepStrictEqual(plan, support.plan)) { throw new Error("Current Windows support producer plan differs from the supplied result"); }
  for (const role of planRoles) {
    if (!isHash(plan[role]?.key)) { throw new Error("Current Windows support plan omits a content-addressed " + role + " generation key"); }
  }
  const io = (dependencies.admitIo || admitIoOutput)(plan, dependencies.ioAdmission),
    ssl = (dependencies.admitOpenSsl || admitOpenSslOutput)(plan, dependencies.openSslAdmission),
    hermes = (dependencies.admitHermes || admitHermesOutput)(plan, dependencies.hermesAdmission);
  checkBuild(support.io?.root === plan.io.output && support.io.receipt === io.receipt && support.io.receiptSha256 === io.receiptSha256 &&
    isDeepStrictEqual(support.io.artifacts, io.artifacts) && support.openssl?.root === plan.openssl.output &&
    support.openssl.receipt === ssl.receipt && support.openssl.receiptSha256 === ssl.receiptSha256 &&
    isDeepStrictEqual(support.openssl.artifacts, ssl.artifacts) && isDeepStrictEqual(support.openssl.files, ssl.files) &&
    support.hermes?.root === plan.hermes.output && support.hermes.receipt === hermes.receipt && support.hermes.before === hermes.before &&
    isDeepStrictEqual(support.hermes.result, hermes.result) && isDeepStrictEqual(support.hermes.runtimeEntries, plan.hermes.runtimeEntries),
  "Current Windows support result differs from original producer re-admission");
  for (const [ name, file ] of Object.entries(sourceReceipts)) { regularFile(file, "Original " + name + " source receipt"); }
  return { plan, io, ssl, hermes };
}

/** @param {string} root @param {Record<string,string>} files @param {Map<string,string>} expected @param {string} label */
function compareHandoffFiles(root, files, expected, label) {
  const actual = new Map();
  for (const [ file, hash ] of Object.entries(files)) {
    const relative = path.relative(root, file).split(path.sep).join("/");
    if (relative === "handoff.json") { continue; }
    checkBuild(relative && !path.isAbsolute(relative) && relative !== ".." && !relative.startsWith("../") && !actual.has(relative),
      label + " handoff contains an aliased or out-of-root file");
    actual.set(relative, hash);
  }
  const difference = [ ...expected ].find(([ relative, hash ]) => actual.get(relative) !== hash)?.[0] ||
    [ ...actual.keys() ].find(relative => !expected.has(relative));
  if (actual.size !== expected.size || difference) {
    throw new Error(label + " handoff payload differs from current original producer inputs" + (difference ? ": " + difference : ""));
  }
}

/** @param {Map<string,string>} expected @param {string} relative @param {string} file @param {string} sha256 @param {string} label */
function admitSelectedFile(expected, relative, file, sha256, label) {
  regularFile(file, label);
  if (!isHash(sha256) || fileHash(file) !== sha256) { throw new Error(label + " changed after original producer admission"); }
  if (expected.has(relative)) { throw new Error("Duplicate selected " + label + " handoff path"); }
  expected.set(relative, sha256);
}

/** @param {any} current @param {Record<string,string>} sourceReceipts @param {Record<string,string>} receiptHashes
 * @param {{io:any,hermes:any}} selected */
function joinCurrentHandoffs(current, sourceReceipts, receiptHashes, selected) {
  const { plan, io, ssl, hermes } = current, expectedIo = new Map(), expectedHermes = new Map(),
    ioRoot = selected.io.root, hermesRoot = selected.hermes.root;
  for (const [ relative, sha256 ] of Object.entries(io.artifacts)) {
    admitSelectedFile(expectedIo, "io-sdk/" + relative, path.join(plan.io.output, ...relative.split("/")), sha256, "Windows I/O artifact");
  }
  admitSelectedFile(expectedIo, "io-sdk/result.json", io.receipt, io.receiptSha256, "Windows I/O receipt");
  const sslConfig = { version: plan.openssl.config.version, jobs: plan.openssl.config.jobs, tools: plan.openssl.config.tools },
    toolsSha256 = sha256Text(JSON.stringify(sslConfig)), sslMembers = sslSelection(ssl.artifacts);
  for (const relative of sslMembers) {
    admitSelectedFile(expectedIo, "openssl-sdk/" + relative, path.join(plan.openssl.output, ...relative.split("/")), ssl.artifacts[relative], "Windows OpenSSL artifact");
  }
  const license = path.join(plan.openssl.output, "source/LICENSE.txt"), licenseSha256 = ssl.files[license];
  admitSelectedFile(expectedIo, "openssl-sdk/source/LICENSE.txt", license, licenseSha256, "Windows OpenSSL license");
  admitSelectedFile(expectedIo, "openssl-sdk/result.json", ssl.receipt, ssl.receiptSha256, "Windows OpenSSL receipt");
  expectedIo.set("openssl-sdk/producer-tools.json", toolsSha256);
  admitSelectedFile(expectedIo, "provenance/io-fetch.json", sourceReceipts["ioFetch"] || "", receiptHashes["ioFetch"] || "", "Original I/O source receipt");
  admitSelectedFile(expectedIo, "provenance/openssl-fetch.json", sourceReceipts["opensslFetch"] || "", receiptHashes["opensslFetch"] || "", "Original OpenSSL source receipt");

  const result = hermes.result, sourceSelection = Object.entries(result.sources).filter(([ name ]) => name === "LICENSE" ||
      name.startsWith("include/") || name.startsWith("API/") || name.startsWith("public/"));
  for (const [ relative, sha256 ] of sourceSelection) {
    admitSelectedFile(expectedHermes, "hermes/source/" + relative, path.join(plan.hermes.output, "source", ...relative.split("/")), sha256, "Windows Hermes source");
  }
  for (const [ name, tail ] of Object.entries(hermesLibraries)) {
    const artifact = result.artifacts[name];
    admitSelectedFile(expectedHermes, "hermes/" + tail, path.join(plan.hermes.output, ...tail.split("/")), artifact?.sha256, "Windows Hermes " + name + " archive");
  }
  const configRoot = path.join(plan.hermes.output, "build/lib/config"), configInventory = windowsControllerPackageInventory(configRoot, "hermes-config");
  for (const row of configInventory.files) {
    admitSelectedFile(expectedHermes, "hermes/build/lib/config/" + row.path, path.join(configRoot, ...row.path.split("/")), row.sha256, "Windows Hermes generated config");
  }
  admitSelectedFile(expectedHermes, "hermes/before.json", hermes.before, fileHash(hermes.before), "Windows Hermes build plan");
  admitSelectedFile(expectedHermes, "hermes/result.json", hermes.receipt, fileHash(hermes.receipt), "Windows Hermes producer receipt");
  admitSelectedFile(expectedHermes, "provenance/hermes-fetch.json", sourceReceipts["hermesFetch"] || "", receiptHashes["hermesFetch"] || "", "Original Hermes source receipt");
  admitSelectedFile(expectedHermes, "provenance/hermes-roots.json", sourceReceipts["hermesRoots"] || "", receiptHashes["hermesRoots"] || "", "Original Hermes roots receipt");
  for (const entry of plan.hermes.runtimeEntries || []) {
    admitSelectedFile(expectedHermes, entry.path, entry.source, entry.sha256, "Pinned Intel runtime input");
  }
  compareHandoffFiles(ioRoot, selected.io.admitted.files, expectedIo, "Windows I/O/OpenSSL");
  compareHandoffFiles(hermesRoot, selected.hermes.admitted.files, expectedHermes, "Windows Hermes");
}

/** @typedef {{version:number,planKeys:{io:string,openssl:string,hermes:string},sourceReceiptHashes:{hermesFetch:string,hermesRoots:string,ioFetch:string,opensslFetch:string},exportRecipeSha256:string}} WindowsExportIdentity */
/** @param {WindowsExportIdentity} identity */
function generationKey(identity) { return sha256Text(JSON.stringify(identity)); }

/** A historical generation is only a retirement candidate, not current-source proof.
 * Read its sealed identity without applying today's recipes to yesterday's payload. @param {string} root */
function generationRecord(root) {
  canonicalDirectory(root, "Windows support export generation");
  verifyBuildDirectoryEntries(root, [ "commit.json", "hermes", "io" ], "Windows support export generation");
  const recordFile = path.join(root, "commit.json"), recordStat = canonicalRecordFile(recordFile, "Windows support export commit"),
    record = readBuildJson(recordFile);
  exactRecord(record, [ "version", "generationKey", "planKeys", "sourceReceiptHashes", "exportRecipeSha256", "localBuildId", "handoffSha256" ], "Windows support export commit");
  const planKeys = /** @type {WindowsExportIdentity["planKeys"]} */ (exactHashes(record.planKeys, planRoles, "Windows support export plan keys")),
    sourceReceiptHashes = /** @type {WindowsExportIdentity["sourceReceiptHashes"]} */ (exactHashes(record.sourceReceiptHashes, sourceReceiptKeys, "Windows support export source receipt pins")),
    pins = /** @type {{io:string,hermes:string}} */ (exactHashes(record.handoffSha256, [ "io", "hermes" ], "Windows support handoff pins")),
    checkedIdentity = { version: record.version, planKeys, sourceReceiptHashes, exportRecipeSha256: record.exportRecipeSha256 };
  checkBuild(record.version === 1 && isHash(record.exportRecipeSha256) && isLocalBuildId(record.localBuildId) &&
    record.generationKey === generationKey(checkedIdentity) && path.basename(root) === record.generationKey && recordStat.nlink === 1,
  "Windows support export commit differs from its stable generation identity");
  for (const role of [ "io", "hermes" ]) {
    canonicalDirectory(path.join(root, role), "Windows support historical role");
  }
  return { identity: checkedIdentity, binding: { localBuildId: record.localBuildId, handoffSha256: pins }};
}

/** @param {string} workspace @param {any} support @param {Record<string,string>} receipts */
function admitExportWorkspace(workspace, support, receipts) {
  checkExportWorkspacePath(workspace, support, receipts);
  admitMarkedWorkspace(workspace, exportMarker, exportMarkerValue, "Windows support export cache",
    { caseInsensitive: process.platform === "win32" });
  const entries = fs.readdirSync(workspace, { withFileTypes: true });
  checkBuild(entries.length <= maxExportGenerations + 1 && !entries.some(entry => entry.name !== exportMarker && !/^[a-f0-9]{64}$/.test(entry.name)),
    "Windows support export cache has unknown or excessive entries; preserve it for inspection");
  return entries.filter(entry => entry.name !== exportMarker).map(entry => {
    const root = path.join(workspace, entry.name);
    checkBuild(isPlainDirectory(entry) && samePath(fs.realpathSync(root), root),
      "Windows support export generation is redirected or not a directory");
    const { binding: record } = generationRecord(root);
    return { generationKey: entry.name, localBuildId: record.localBuildId, roots: { io: path.join(root, "io"), hermes: path.join(root, "hermes") },
      handoffSha256: record.handoffSha256, currentSourceAdmitted: false };
  });
}

/** Export the current support closure or re-admit its existing generation, then delete older
 * generations; retirementCandidates lists the deleted ones.
 * @param {any} support @param {{workspace:string,sourceReceipts:{hermesFetch:string,hermesRoots:string,ioFetch:string,opensslFetch:string}}} options
 * @param {{planSupport?:typeof windowsSupportPlan,admitIo?:typeof admitIoOutput,
 * admitOpenSsl?:typeof admitOpenSslOutput,admitHermes?:typeof admitHermesOutput,
 * ioAdmission?:Parameters<typeof admitIoOutput>[1],openSslAdmission?:Parameters<typeof admitOpenSslOutput>[1],
 * hermesAdmission?:Parameters<typeof admitHermesOutput>[1],export?:typeof exportLocalWindowsSupport,
 * readHandoff?:typeof windowsLocalControllerHandoffInputs,id?:()=>string}} [dependencies]
 * @returns {ReturnType<typeof exportLocalWindowsSupport> & {generationKey:string,reused:boolean,retirementCandidates:Array<any>}} */
function exportOrAdmitLocalWindowsSupport(support, options, dependencies = {}) {
  checkBuild(options && hasExactBuildFields(options, [ "sourceReceipts", "workspace" ]) && typeof options.workspace === "string" && options.sourceReceipts &&
    hasExactBuildFields(options.sourceReceipts, sourceReceiptKeys),
  "Windows support export admission needs one stable cache workspace and four original source receipts");
  const receipts = /** @type {Record<string,string>} */ (options.sourceReceipts), current = admitCurrentSupport(support, receipts, dependencies),
    receiptHashes = /** @type {WindowsExportIdentity["sourceReceiptHashes"]} */ (Object.fromEntries(sourceReceiptKeys.map(name => [ name, fileHash(receipts[name] || "") ]))),
    planKeys = /** @type {WindowsExportIdentity["planKeys"]} */ (Object.fromEntries(planRoles.map(name => [ name, current.plan[name].key ]))),
    exportRecipeSha256 = sha256Text(JSON.stringify(sourceInputs(repo, [], exportRecipeFiles))),
    identity = /** @type {WindowsExportIdentity} */ ({ version: 1, planKeys, sourceReceiptHashes: receiptHashes, exportRecipeSha256 }), key = generationKey(identity),
    readHandoff = dependencies.readHandoff || windowsLocalControllerHandoffInputs,
    generations = admitExportWorkspace(options.workspace, support, receipts), existing = generations.find(row => row.generationKey === key);
  const generationRoot = path.join(options.workspace, key), roots = { io: path.join(generationRoot, "io"),
    hermes: path.join(generationRoot, "hermes") };
  /** @type {ReturnType<typeof generationRecord>["binding"]|undefined} */
  let published;

  // Reopen both committed handoffs. Cold builds must also match the exact pair just published.
  const reopen = () => {
    const { identity: committed, binding } = generationRecord(generationRoot);
    checkBuild(isDeepStrictEqual(committed, identity) && (!published || isDeepStrictEqual(binding, published)),
      "Windows support export commit differs from its current generation identity");
    const { localBuildId, handoffSha256 } = binding,
      io = readHandoff(path.join(generationRoot, "io"), { kind: "io", localBuildId, handoffSha256: handoffSha256.io }),
      hermes = readHandoff(path.join(generationRoot, "hermes"), { kind: "hermes", localBuildId, handoffSha256: handoffSha256.hermes });
    checkBuild(io.kind === "io" && hermes.kind === "hermes" && io.localBuildId === localBuildId && hermes.localBuildId === localBuildId &&
      io.files[path.join(generationRoot, "io/provenance/io-fetch.json")] === receiptHashes.ioFetch &&
      io.files[path.join(generationRoot, "io/provenance/openssl-fetch.json")] === receiptHashes.opensslFetch &&
      hermes.files[path.join(generationRoot, "hermes/provenance/hermes-fetch.json")] === receiptHashes.hermesFetch &&
      hermes.files[path.join(generationRoot, "hermes/provenance/hermes-roots.json")] === receiptHashes.hermesRoots,
    "Windows support export commit does not bind both selected handoffs and original receipts");
    return { localBuildId, io: handoffResult(roots.io, handoffSha256.io, io),
      hermes: handoffResult(roots.hermes, handoffSha256.hermes, hermes) };
  };
  if (existing) { joinCurrentHandoffs(current, receipts, receiptHashes, reopen()); } else {
    checkBuild(generations.length < maxExportGenerations,
      "Windows support export cache reached its generation bound; preserve it for inspection");
    const id = (dependencies.id || randomUUID)();
    checkBuild(/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i.test(id),
      "Windows support export needs a UUIDv4 local build identity");
    fs.mkdirSync(generationRoot, { mode: 0o700 });
    const publish = dependencies.export || exportLocalWindowsSupport,
      result = publish(support, { localBuildId: id, roots, sourceReceipts: receipts });
    checkBuild(result.localBuildId === id && result.io?.root === roots.io && result.hermes?.root === roots.hermes,
      "Windows support exporter returned unexpected generation roots or identity");
    const after = admitCurrentSupport(support, receipts, dependencies);
    checkBuild(isDeepStrictEqual(current.plan, after.plan), "Original Windows support plan changed during handoff export");
    const pins = { io: result.io.handoffSha256, hermes: result.hermes.handoffSha256 };
    joinCurrentHandoffs(after, receipts, receiptHashes, {
      io: handoffResult(roots.io, pins.io, result.io.admitted),
      hermes: handoffResult(roots.hermes, pins.hermes, result.hermes.admitted) });
    assertSourceReceiptsUnchanged(receipts, receiptHashes, "handoff export");
    published = { localBuildId: id, handoffSha256: pins };
    writeJsonExclusive(path.join(generationRoot, "commit.json"), { ...identity, generationKey: key, ...published }, 0o600);
  }
  const latest = admitCurrentSupport(support, receipts, dependencies), result = reopen();
  if (!isDeepStrictEqual(current.plan, latest.plan)) {
    const phase = existing ? "warm handoff admission" : "handoff commit";
    throw new Error("Original Windows support plan changed during " + phase);
  }
  joinCurrentHandoffs(latest, receipts, receiptHashes, result);
  assertSourceReceiptsUnchanged(receipts, receiptHashes, existing ? "warm export admission" : "handoff commit");
  return { ...result, generationKey: key, reused: Boolean(existing),
    retirementCandidates: retireGenerations(options.workspace, generations, key) };
}

/** Delete every admitted generation except the current one and return the deleted rows. Only the
 * current generation is read by this build, and the held Engineering build lock serializes builds
 * of one checkout. admitExportWorkspace proved each row is a direct 64-hex canonical directory; the
 * re-check here rejects a swap since then, and rmSync unlinks nested links instead of following them.
 * @param {string} workspace @param {ReturnType<typeof admitExportWorkspace>} generations @param {string} current */
function retireGenerations(workspace, generations, current) {
  const retired = generations.filter(row => row.generationKey !== current);
  for (const row of retired) {
    canonicalDirectory(path.join(workspace, row.generationKey), "Retired Windows support export generation");
    fs.rmSync(path.join(workspace, row.generationKey), { recursive: true });
  }
  return retired;
}

/** @param {Record<string,string>} receipts @param {WindowsExportIdentity["sourceReceiptHashes"]} hashes @param {string} phase */
function assertSourceReceiptsUnchanged(receipts, hashes, phase) {
  for (const name of sourceReceiptKeys) {
    const file = Reflect.get(receipts, name), expected = Reflect.get(hashes, name);
    checkBuild(typeof file === "string" && typeof expected === "string" && fileHash(file) === expected,
      "Original source receipt changed during " + phase);
  }
}

/** @param {string} root @param {string} handoffSha256 @param {any} admitted */
function handoffResult(root, handoffSha256, admitted) {
  const handoff = path.join(root, "handoff.json"), files = Object.keys(admitted.files).filter(file => file !== handoff),
    bytes = files.reduce((total, file) => total + fs.statSync(file).size, 0);
  if (files.length > 50000 || bytes > (512 << 20)) { throw new Error("Windows support handoff exceeds its public admission bounds"); }
  return { root, handoff: path.join(root, "handoff.json"), handoffSha256, files: files.length, bytes, admitted };
}

module.exports = { exportLocalWindowsSupport, exportOrAdmitLocalWindowsSupport, verifyIntelRuntimeSources,
  regularFile, samePath, selectSupportTools, validateWindowsSupportTools, windowsSupportPlan, admitWindowsSupportWorkspace,
  admitIoOutput, admitOpenSslOutput, admitHermesOutput, managedOutputCandidates, managedCoreCandidates, retireManagedOutputs,
  buildLocalNativeWindowsSupport };
