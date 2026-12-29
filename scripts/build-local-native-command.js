"use strict";

const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"),
  { isDeepStrictEqual } = require("node:util");
const local = require("./build-local-native-sdk"),
  { checkNativeNoticeReview, reviewedBuildNode } = require("./check-native-notices"),
  { isPlainFile, isPlainDirectory, existingEntry, checkCommand, commandSucceeded, checkBuild,
    requireBuildFields, canonicalBuildDirectory, fileHash, scriptIdentity, readBuildJson,
    readBuildJsonSnapshot, writeJsonExclusive, sha256Text, hasBuildDirectoryEntries, isSha256, isUuid,
    hasControlChar, invokeCli, regularInputFile } = require("./build-source-inputs");
const { nativeSdkEnvironment } = require("./build-environment");
const repo = fs.realpathSync(path.resolve(__dirname, ".."));

/** Install only the exact archive/checksum pair after the shared package audit succeeds.
 * Callers hold the build lock. Private same-filesystem staging preserves existing outputs;
 * exclusive hard-link installation also refuses uncoordinated destination-file creation.
 * @param {{archive:{path:string,sha256:string},sidecar:string}} result @param {string} destination */
function publishLocalDistribution(result, destination) {
  canonicalBuildDirectory(destination, "Release destination");
  for (const file of [ result.archive.path, result.sidecar ]) {
    checkBuild(regularInputFile(file, "Release input").nlink === 1,
      "Release input must be a canonical regular file: " + file);
  }
  const name = path.basename(result.archive.path), sidecarName = name + ".sha256";
  checkBuild(/^mom-v[0-9][0-9A-Za-z.-]*-(?:lin\.tgz|win\.zip)$/.test(name) &&
    isSha256(result.archive.sha256) && fileHash(result.archive.path) === result.archive.sha256 &&
    fs.readFileSync(result.sidecar, "utf8") === `${result.archive.sha256}  ${name}\n`,
  "Local release publication requires the verified archive and exact checksum sidecar");
  const previous = new Map();
  for (const item of [ name, sidecarName ]) {
    const stat = existingEntry(path.join(destination, item));
    checkBuild(!stat || (isPlainFile(stat) && stat.nlink === 1),
      "Refusing to replace a non-regular release output: " + item);
    previous.set(item, stat);
  }
  const stage = fs.mkdtempSync(path.join(destination, "mom-release-publish-"));
  let complete = false;
  /** @type {string[]} */ const saved = [];
  /** @type {{name:string,stat:fs.Stats}[]} */ const installed = [];
  try {
    fs.copyFileSync(result.archive.path, path.join(stage, name), fs.constants.COPYFILE_EXCL);
    fs.copyFileSync(result.sidecar, path.join(stage, sidecarName), fs.constants.COPYFILE_EXCL);
    checkBuild(fileHash(path.join(stage, name)) === result.archive.sha256 &&
      fs.readFileSync(path.join(stage, sidecarName), "utf8") === `${result.archive.sha256}  ${name}\n`,
    "Release archive/checksum changed while copying");
    // Withdraw the old checksum first; interruption must not leave it certifying new bytes.
    for (const item of [ sidecarName, name ]) {
      const target = path.join(destination, item);
      const current = existingEntry(target), prior = previous.get(item);
      checkBuild(Boolean(current) === Boolean(prior) && (!current || !prior ||
        ![ "dev", "ino", "size", "mtimeMs", "ctimeMs", "nlink" ].some(key => Reflect.get(current, key) !== Reflect.get(prior, key))),
      "Release output changed during publication: " + item);
      if (current) {
        const backup = path.join(stage, "old-" + item);
        fs.renameSync(target, backup); saved.push(item);
        const moved = fs.lstatSync(backup);
        checkBuild(![ "dev", "ino", "size", "mtimeMs", "nlink" ].some(key => Reflect.get(moved, key) !== Reflect.get(current, key)),
          "Release output changed while withdrawing: " + item);
      }
    }
    for (const item of [ name, sidecarName ]) {
      const source = path.join(stage, item), stat = fs.lstatSync(source);
      fs.linkSync(source, path.join(destination, item)); installed.push({ name: item, stat });
      fs.unlinkSync(source);
    }
    complete = true;
  } catch (error) {
    try {
      for (const item of installed.reverse()) {
        const target = path.join(destination, item.name), current = existingEntry(target);
        if (!current || current.dev !== item.stat.dev || current.ino !== item.stat.ino ||
            current.size !== item.stat.size || current.mtimeMs !== item.stat.mtimeMs) {
          throw new Error("Release output changed during recovery: " + item.name, { cause: error });
        }
        fs.unlinkSync(target);
      }
      for (const item of saved.reverse()) {
        const target = path.join(destination, item);
        if (existingEntry(target)) { throw new Error("Refusing to overwrite a foreign output during recovery: " + item, { cause: error }); }
        const source = path.join(stage, "old-" + item);
        fs.linkSync(source, target); fs.unlinkSync(source);
      }
      complete = true;
    } catch (recovery) { throw new AggregateError([ error, recovery ], "Local release recovery failed; preserved originals at " + stage, { cause: recovery }); }
    throw error;
  } finally { if (complete) { fs.rmSync(stage, { recursive: true, force: true }); } }
  return { archive: path.join(destination, name), sidecar: path.join(destination, sidecarName), sha256: result.archive.sha256 };
}

/** SDK preparation, application linking and packing share one verified host-side limit.
 * SDK stages retain their admission checks and incremental caches without escaping that scope.
 * @param {string} workspace */
function runLocalNativeRelease(workspace) {
  local.verifyCurrentMemoryScope();
  require("./build-release").releaseVersion(process.env);
  local.admitWorkspace(workspace, repo);
  const stage = path.join(workspace, "release-work"), env = { ...process.env, MOM_LOCAL_NATIVE_SCOPE: "1" };
  // One slot bounds failed-link disk growth. Never erase an earlier run's diagnostics.
  if (existingEntry(stage)) { throw new Error("Inspect preserved release work before retrying: " + stage); }
  fs.mkdirSync(stage, { mode: 0o700 });
  let published = false;
  try {
    // The SDK producers and the application link both use the pinned glibc sysroot.
    const sysrootEnv = local.ensureLocalLinuxSysroot(workspace, env),
      sdk = require("./build-local-native-linux-sdk").buildLocalLinuxSdk({ workspace }, { environment: sysrootEnv }),
      result = api.buildLocalNativeDistribution(sdk, path.join(stage, "candidate"), sysrootEnv),
      output = publishLocalDistribution(result, repo);
    published = true;
    console.log(`[native] Built ${output.archive}\n[native] SHA256 ${output.sha256}; build audited, not runtime/publication qualified.`);
    return output;
  } finally {
    // Only this invocation's fresh private directory is discarded, never shared object/SDK caches.
    if (published) { fs.rmSync(stage, { recursive: true }); } else if (fs.readdirSync(stage).length === 0) { fs.rmdirSync(stage); } else {
      console.error("[native] Preserved failed release work: " + stage);
    }
  }
}

/** The existing Engineering lock also protects its Core cache when the native frontdoor uses it.
 * @param {NodeJS.ProcessEnv} [environment]
 * @param {(command:string,args:string[],options:import('node:child_process').SpawnSyncOptions)=>{status:number|null,error?:Error}} [spawn]
 * @param {{platform?:NodeJS.Platform,arch?:string,launchWindows?:(env:NodeJS.ProcessEnv,launch:typeof spawn)=>number}} [dependencies] */
function launchLocalNativeRelease(environment = process.env, spawn = spawnSync, dependencies = {}) {
  const env = nativeSdkEnvironment(environment);
  require("./build-release").releaseVersion(env);
  const platform = dependencies.platform || process.platform, arch = dependencies.arch || process.arch;
  if (platform === "win32" && arch === "x64") {
    return (dependencies.launchWindows || require("./build-local-native-windows-command").launchLocalNativeWindowsRelease)(env, spawn);
  }
  checkBuild(platform === "linux" && arch === "x64",
    "Automatic local release preparation requires Linux x64 or Windows x64 with WSL2");
  // Fail before creating caches or acquiring sources when the job setting or installed prerequisites are invalid.
  const jobs = String(local.localBuildJobs(env)), memoryMax = local.localMemoryMax(env);
  require("./build-local-native-linux-sdk").preflightLocalLinuxSdk({ environment: env });
  const tools = local.localTools(env), workspace = local.defaultWorkspace(),
    args = local.lockedReleaseArgs(tools.systemdRun, memoryMax, __filename, "--build", [ workspace ]),
    result = spawn("bash", args, { cwd: repo, env: { ...env, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: jobs }, stdio: "inherit" });
  if (result.error) { throw result.error; }
  return result.status ?? 1;
}

invokeCli(require.main === module, ([ command, workspace, ...extra ]) => {
  if (command !== "--build" || !workspace || extra.length) { throw new Error("Internal local release command; use npm run build:release"); }
  runLocalNativeRelease(workspace);
});

/** wsl.exe emits UTF-16LE to a redirected pipe on supported Windows versions.
 * @param {string | Buffer | null | undefined} value */
function wslText(value) {
  const text = Buffer.isBuffer(value) ? value.toString(value.includes(0) ? "utf16le" : "utf8") : value || "";
  if (text.length > 1 << 20 || Array.from(text).some(char =>
    char.charCodeAt(0) < 32 && !"\t\r\n".includes(char) || char.charCodeAt(0) === 127)) { throw new Error("Invalid WSL probe output"); }
  return text.replace(/^\uFEFF/, "");
}

/** Do not guess a default when several developer distributions are installed. WSL names are
 * case-insensitive, so MOM_WSL_DISTRO selects the installed row's own spelling.
 * @param {string} names @param {string} versions @param {string} [requested] */
function selectWsl2Distribution(names, versions, requested = "") {
  const rows = names.split(/\r?\n/).map(row => row.trim()).filter(Boolean),
    match = rows.find(row => row.toLowerCase() === requested.toLowerCase());
  if (!rows.length || rows.length > 64 || new Set(rows.map(row => row.toLowerCase())).size !== rows.length ||
      rows.some(row => row.length > 128 || /^-/.test(row) || hasControlChar(row)) ||
      requested && !match) { throw new Error("Select an installed WSL2 distribution with MOM_WSL_DISTRO"); }
  if (!requested && rows.length !== 1) { throw new Error("Multiple WSL distributions installed; set MOM_WSL_DISTRO explicitly"); }
  const selected = match || rows[0];
  if (!selected) { throw new Error("No WSL2 distribution selected"); }
  const escaped = selected.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
    matching = versions.split(/\r?\n/).filter(row => new RegExp("^\\s*\\*?\\s*" + escaped + "\\s+.+?\\s+[12]\\s*$").test(row));
  if (matching.length !== 1 || !/\s2\s*$/.test(matching[0] || "")) { throw new Error("Selected distribution must use WSL2, not WSL1: " + selected); }
  return selected;
}

/** Prove one WSL2 runtime and round-trip the exact canonical checkout, using argv only.
 * The selected script path is derived from this checkout, never accepted from probe output.
 * @param {string} checkout @param {NodeJS.ProcessEnv} [environment]
 * @param {{platform?:NodeJS.Platform,arch?:string,spawn?:typeof spawnSync,realpath?:(file:string)=>string}} [dependencies] */
function prepareWindowsWslRelease(checkout, environment = process.env, dependencies = {}) {
  checkBuild((dependencies.platform || process.platform) === "win32" && (dependencies.arch || process.arch) === "x64",
    "The Windows WSL release entrypoint requires Windows x64");
  const realpath = dependencies.realpath || fs.realpathSync, spawn = dependencies.spawn || spawnSync,
    systemRoot = environment["SystemRoot"] || "C:\\Windows", executable = realpath(path.win32.join(systemRoot, "System32/wsl.exe"));
  checkBuild(path.win32.isAbsolute(checkout) && !/[\r\n\0]/.test(checkout) &&
    path.win32.normalize(checkout).toLowerCase() === realpath(checkout).toLowerCase() &&
    executable.toLowerCase() === path.win32.join(systemRoot, "System32/wsl.exe").toLowerCase(),
  "WSL release needs the canonical checkout and system wsl.exe");
  /** @param {string[]} args */
  const query = args => {
    const result = spawn(executable, args, { env: environment, windowsHide: true, timeout: 30000, maxBuffer: 1 << 20, shell: false });
    checkCommand(result, () => "WSL release preflight failed: " + args[0]);
    return wslText(result.stdout).trim();
  };
  const distribution = selectWsl2Distribution(query([ "--list", "--quiet" ]), query([ "--list", "--verbose" ]), environment["MOM_WSL_DISTRO"] || ""),
    prefix = [ "--distribution", distribution, "--exec" ],
    kernel = query([ ...prefix, "/usr/bin/uname", "-r" ]);
  if (!/microsoft.*wsl2/i.test(kernel)) { throw new Error("Selected WSL runtime did not prove a WSL2 kernel"); }
  const mapped = query([ ...prefix, "/usr/bin/wslpath", "-u", checkout ]);
  checkBuild(path.posix.isAbsolute(mapped) && path.posix.normalize(mapped) === mapped && !/[\r\n\0]/.test(mapped) &&
    path.win32.normalize(query([ ...prefix, "/usr/bin/wslpath", "-w", mapped ])).toLowerCase() === checkout.toLowerCase(),
  "WSL checkout path does not round-trip to the selected Windows checkout");
  return { executable, distribution, checkout: mapped, prefix };
}

/** @param {string} value */
function validWindowsPath(value) {
  return typeof value === "string" && value.length <= 4096 && path.win32.isAbsolute(value) &&
    path.win32.normalize(value).toLowerCase() === value.toLowerCase() && !/[\r\n\0]/.test(value);
}

/** @param {string} root @param {string} member */
function windowsContained(root, member) {
  const relative = path.win32.relative(root, member);
  return Boolean(relative) && !path.win32.isAbsolute(relative) && relative !== ".." && !relative.startsWith("..\\");
}

/** Carry only the original identity and handoff pins across the bridge.
 * @param {string} localBuildId @param {{root:string,handoffSha256:string}} io @param {typeof io} hermes */
function controllerReferences(localBuildId, io, hermes) {
  /** @param {typeof io} row @param {"io"|"hermes"} kind */
  const reference = (row, kind) => ({ root: row.root, handoffSha256: row.handoffSha256, admitted: { kind, localBuildId }});
  return { localBuildId, io: reference(io, "io"), hermes: reference(hermes, "hermes") };
}

/** Both bridge endpoints check the exact wire format and the shared build identity.
 * Windows writes local paths and a new UUIDv4. WSL additionally checks the original
 * native paths against the preflighted roots before any path mapping.
 * @param {unknown} value @param {{supportWorkspace:string,exportWorkspace:string}} [roots] */
function windowsSupportResult(value, roots) {
  const result = requireBuildFields(value,
      [ "controllerSupport", "coreArchive", "coreReceipt", "exportRetirementCandidates", "supportRetirementCandidates" ],
      roots ? "Windows support/Core bridge result" : "Windows support command result"),
    controller = requireBuildFields(result["controllerSupport"], [ "hermes", "io", "localBuildId" ],
      roots ? "Windows controller-support references" : "Controller support result"),
    id = controller["localBuildId"], archive = result["coreArchive"],
    receipt = requireBuildFields(result["coreReceipt"], [ "path", "sha256" ], "Windows Core receipt reference");
  if (roots) {
    const retired = requireBuildFields(result["supportRetirementCandidates"], [ "core", "hermes", "io", "openssl" ], "Windows support retirement candidates");
    checkBuild(isUuid(id) && validWindowsPath(archive) && validWindowsPath(receipt["path"]) &&
      isSha256(receipt["sha256"]) && windowsContained(roots.supportWorkspace, archive) &&
      path.win32.dirname(archive).toLowerCase() === path.win32.dirname(receipt["path"]).toLowerCase() &&
      path.win32.basename(receipt["path"]).toLowerCase() === "inputs.json" &&
      Object.values(retired).every(Array.isArray) && Array.isArray(result["exportRetirementCandidates"]),
    "Windows support bridge returned invalid original Core or identity references");
  } else {
    checkBuild(typeof id === "string" && /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i.test(id),
      "Windows support command result has an invalid local build identity");
    checkBuild(typeof archive === "string" && path.isAbsolute(archive) && Array.isArray(result["exportRetirementCandidates"]),
      "Windows support command result is incomplete");
  }
  for (const kind of [ "io", "hermes" ]) {
    const row = requireBuildFields(controller[kind], [ "admitted", "handoffSha256", "root" ],
        roots ? "Windows " + kind + " handoff reference" : "Controller " + kind + " result"),
      admitted = requireBuildFields(row["admitted"], [ "kind", "localBuildId" ],
        roots ? "Windows " + kind + " handoff identity" : "Controller " + kind + " admission");
    checkBuild(admitted["kind"] === kind && admitted["localBuildId"] === id && isSha256(row["handoffSha256"]) &&
      (roots ? validWindowsPath(row["root"]) && windowsContained(roots.exportWorkspace, row["root"]) :
        typeof row["root"] === "string" && path.isAbsolute(row["root"])),
    roots ? "Windows " + kind + " handoff does not retain the original export identity" :
      "Windows support command result has an invalid " + kind + " handoff reference");
  }
  return result;
}


/** @param {string} file */
function canonicalFile(file) {
  const stat = fs.lstatSync(file);
  checkBuild(isPlainFile(stat) && stat.nlink === 1 && fs.realpathSync(file) === file,
    "WSL build dependency is not a canonical regular file: " + file);
  return stat;
}

/** Prepare once, then rehash without npm/network or changes to the Windows checkout.
 * The outer coordinator owns the build lock and the verified aggregate memory limit.
 * @param {string} workspace
 * @param {{verifyScope?:()=>unknown,nodeVersion?:string,npmCli?:string,run?:typeof spawnSync,environment?:NodeJS.ProcessEnv}} [dependencies] */
function prepareLocalWslNode(workspace, dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("WSL build dependencies require Linux x64"); }
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  const nodeVersion = dependencies.nodeVersion || process.version;
  const expectedNode = reviewedBuildNode();
  if (nodeVersion !== expectedNode) { throw new Error("WSL requires pinned build Node.js " + expectedNode); }
  local.admitWorkspace(workspace, repo);
  const packageFile = path.join(repo, "package.json"), lockFile = path.join(repo, "package-lock.json"),
    packageBytes = fs.readFileSync(packageFile), lockBytes = fs.readFileSync(lockFile), pkg = JSON.parse(packageBytes.toString("utf8")),
    lock = JSON.parse(lockBytes.toString("utf8")), npmCli = fs.realpathSync(dependencies.npmCli || path.join(path.dirname(process.execPath), "npm")),
    version = pkg.devDependencies?.esbuild, platformPackage = lock.packages?.["node_modules/@esbuild/linux-x64"];
  canonicalFile(npmCli);
  checkBuild(/^\d+\.\d+\.\d+$/.test(version || "") && lock.packages?.["node_modules/esbuild"]?.version === version &&
    platformPackage?.version === version && /^sha512-[A-Za-z0-9+/]+=*$/.test(platformPackage.integrity || ""),
  "WSL esbuild dependency must have its exact version and platform integrity in the maintained lockfile");
  const inputs = { package: fileHash(packageFile), lock: fileHash(lockFile), npm: { path: npmCli, sha256: fileHash(npmCli) },
      node: nodeVersion, recipe: scriptIdentity(__filename) },
    key = sha256Text(JSON.stringify(inputs)), parent = path.join(workspace, "wsl-node-dependencies"),
    root = path.join(parent, key), binary = path.join(root, "node_modules/@esbuild/linux-x64/bin/esbuild"),
    receipt = path.join(root, "admitted.json"), existing = existingEntry(root),
    run = dependencies.run || spawnSync;
  if (!fs.existsSync(parent)) { fs.mkdirSync(parent, { mode: 0o700 }); }
  checkBuild(isPlainDirectory(fs.lstatSync(parent)) && fs.realpathSync(parent) === parent,
    "WSL dependency cache parent is redirected");
  checkBuild(!existing || (isPlainDirectory(existing) && fs.realpathSync(root) === root),
    "WSL dependency generation is redirected");
  if (!existing) {
    fs.mkdirSync(root, { mode: 0o700 });
    fs.writeFileSync(path.join(root, "package.json"), packageBytes, { flag: "wx" });
    fs.writeFileSync(path.join(root, "package-lock.json"), lockBytes, { flag: "wx" });
    // npm refuses one path loaded twice as user/global configuration.
    const userConfig = path.join(root, "npm-userconfig"), globalConfig = path.join(root, "npm-globalconfig");
    for (const file of [ userConfig, globalConfig ]) { fs.writeFileSync(file, "", { flag: "wx", mode: 0o600 }); }
    const cache = path.join(root, "npm-cache"), env = { ...process.env, ...(dependencies.environment || {}),
      PATH: [ path.dirname(process.execPath), "/usr/bin", "/bin" ].join(":"), npm_config_logs_max: "1" };
    const result = run(process.execPath, [ npmCli, "ci", "--prefix", root, "--ignore-scripts", "--include=dev", "--include=optional",
      "--no-audit", "--no-fund", "--userconfig=" + userConfig, "--globalconfig=" + globalConfig, "--cache", cache ],
    { cwd: root, env, stdio: "inherit", timeout: 10 * 60 * 1000 });
    checkCommand(result, "WSL dependency installation failed; preserve " + root);
    for (const file of [ userConfig, globalConfig ]) {
      checkBuild(canonicalFile(file).size === 0, "Private npm config changed during dependency acquisition");
      fs.unlinkSync(file);
    }
    // Only this fresh invocation's reproducible download cache is removed, after npm exits.
    if (fs.existsSync(cache)) {
      const cacheStat = fs.lstatSync(cache);
      checkBuild(isPlainDirectory(cacheStat) && fs.realpathSync(cache) === cache,
        "WSL npm download cache is redirected; preserve it");
      fs.rmSync(cache, { recursive: true });
    }
    const stat = canonicalFile(binary), probe = run(binary, [ "--version" ], { encoding: "utf8", timeout: 10000, maxBuffer: 4096 });
    checkBuild((stat.mode & 0o111) && stat.size <= 32 << 20 && commandSucceeded(probe) && String(probe.stdout).trim() === version,
      "WSL bundler is not the pinned Linux esbuild executable");
    writeJsonExclusive(receipt, { version: 1, inputs, binary: { path: binary, sha256: fileHash(binary), bytes: stat.size }}, 0o444);
  }
  checkBuild(hasBuildDirectoryEntries(root, [ "admitted.json", "node_modules", "package-lock.json", "package.json" ]),
    "WSL dependency generation is incomplete or contains unknown state; preserve it");
  canonicalFile(receipt);
  const record = readBuildJson(receipt), stat = canonicalFile(binary);
  for (const [ name, expected ] of /** @type {Array<[string,string]>} */ ([[ "package.json", inputs.package ], [ "package-lock.json", inputs.lock ]])) {
    canonicalFile(path.join(root, name));
    checkBuild(fileHash(path.join(root, name)) === expected, "WSL dependency source copy changed: " + name);
  }
  checkBuild(record.version === 1 && isDeepStrictEqual(record.inputs, inputs) && record.binary?.path === binary &&
    record.binary.sha256 === fileHash(binary) && record.binary.bytes === stat.size && (stat.mode & 0o111) &&
    fileHash(packageFile) === inputs.package && fileHash(lockFile) === inputs.lock && fileHash(npmCli) === inputs.npm.sha256,
  "WSL build dependency or original lock/tool inputs changed");
  return { root, binary, sha256: record.binary.sha256, version, reused: Boolean(existing) };
}


/** Build, compress, audit and package a prepared SDK on Linux without running the miner.
 * The shared release producer selects ELF or PE from the admitted descriptor; WSL uses
 * this same assembly path for Windows instead of maintaining another packaging recipe.
 * Callers own the build lock and select a fresh output; unknown evidence is never cleared.
 * @param {{workspace:string,configFile:string,tools:ReturnType<typeof local.localTools>}} sdk
 * @param {string} output @param {NodeJS.ProcessEnv} [environment]
 * @param {{verifyScope?:()=>unknown,review?:typeof checkNativeNoticeReview,
 * preparePacking?:typeof prepareNativePackingTool,build?:typeof import('./build-release').buildNativeArtifact,
 * audit?:typeof import('./check-native-release').auditNativeRelease,
 * package?:typeof import('./package-native-release').packageNativeRelease}} [dependencies] */
function buildLocalNativeDistribution(sdk, output, environment = process.env, dependencies = {}) {
  (dependencies.verifyScope || local.verifyCurrentMemoryScope)();
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local distribution assembly requires Linux x64"); }
  const relative = sdk && typeof sdk.workspace === "string" ? path.relative(sdk.workspace, output) : "";
  checkBuild(sdk && path.isAbsolute(sdk.workspace) && fs.realpathSync(sdk.workspace) === sdk.workspace &&
    path.isAbsolute(sdk.configFile) && fs.realpathSync(sdk.configFile) === sdk.configFile &&
    path.isAbsolute(output) && path.resolve(output) === output &&
    relative && relative !== ".." && !relative.startsWith(".." + path.sep) && !path.isAbsolute(relative) &&
    fs.realpathSync(path.dirname(output)) === path.dirname(output) && !hasControlChar(output) &&
    ![ output, output + ".unpacked" ].some(file => existingEntry(file)),
  "Local distribution requires an admitted SDK and fresh workspace-owned output");
  local.admitWorkspace(sdk.workspace, repo);
  const version = require("./build-release").releaseVersion(environment),
    notices = path.join(repo, "THIRD-PARTY-NOTICES.txt"), review = (dependencies.review || checkNativeNoticeReview)(),
    { value: config, sha256: configHash } = readBuildJsonSnapshot(sdk.configFile);
  checkBuild(review.notice && review.notice.sha256 === fileHash(notices) &&
    config.notices && config.notices.path === notices && config.notices.sha256 === review.notice.sha256,
  "Local SDK descriptor must bind the current reviewed distribution notices");
  const env = { ...environment, MOM_AOT_BUILD_ONLY: "1", MOM_BUILD_JOBS: String(local.localBuildJobs(environment)) },
    packing = (dependencies.preparePacking || prepareNativePackingTool)(path.join(sdk.workspace, "packing-tool"), env),
    artifact = (dependencies.build || require("./build-release").buildNativeArtifact)(sdk.configFile, output, packing, env),
    entrypoint = path.join(output, "entrypoint.json"),
    audit = dependencies.audit || require("./check-native-release").auditNativeRelease;
  audit(entrypoint);
  const archive = (dependencies.package || require("./package-native-release").packageNativeRelease)(
    entrypoint, sdk.tools.cmake, version);
  audit(entrypoint, { archive: { path: archive.archive.path, tool: sdk.tools.cmake }});
  checkBuild(fileHash(sdk.configFile) === configHash && fileHash(artifact.artifact.path) === artifact.artifact.sha256 &&
    fileHash(archive.archive.path) === archive.archive.sha256 && fileHash(notices) === review.notice.sha256,
  "Local distribution inputs changed during assembly");
  const sidecar = archive.archive.path + ".sha256";
  fs.writeFileSync(sidecar, `${archive.archive.sha256}  ${path.basename(archive.archive.path)}\n`, { flag: "wx", mode: 0o600 });
  return { archive: archive.archive, sidecar, executable: artifact.artifact,
    buildOnly: true, runtimeTested: false, publicationQualified: false };
}

const packingToolCatalog = require("./native-packing-tool.json");

/** Read only the catalog's exact canonical regular file, without following links.
 * @param {string} file @param {{bytes:number,sha256:string}} pin */
function admitPackingFile(file, pin) {
  const stat = fs.lstatSync(file);
  if (!isPlainFile(stat) || stat.nlink !== 1 || fs.realpathSync(file) !== file ||
      stat.size !== pin.bytes || fileHash(file) !== pin.sha256) { throw new Error("Pinned packing tool bytes differ: " + file); }
}

/** Fetch just the official pinned archive and extract one member to an exclusive file.
 * Acquisition happens in a private partial directory that is renamed into place only after
 * admission, so a failed download never blocks the next run; unknown final directories are preserved.
 * @param {string} output @param {NodeJS.ProcessEnv} [env] @param {typeof spawnSync} [spawn] */
function prepareNativePackingTool(output, env = process.env, spawn = spawnSync) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("The pinned packing host tool requires Linux x64"); }
  if (!path.isAbsolute(output) || path.resolve(output) !== output || /[\0\r\n]/.test(output) ||
      fs.realpathSync(path.dirname(output)) !== path.dirname(output)) { throw new Error("Packing tool needs a canonical existing parent"); }
  if (!/^\d+\.\d+\.\d+$/.test(packingToolCatalog.version) || packingToolCatalog.platform !== "linux" || packingToolCatalog.architecture !== "x64" ||
      packingToolCatalog.archive.url !== `https://github.com/upx/upx/releases/download/v${packingToolCatalog.version}/upx-${packingToolCatalog.version}-amd64_linux.tar.xz` ||
      packingToolCatalog.executable.member !== `upx-${packingToolCatalog.version}-amd64_linux/upx` ||
      ![ packingToolCatalog.archive, packingToolCatalog.executable ].every(row => Number.isSafeInteger(row.bytes) && row.bytes > 0 && row.bytes < (16 << 20) && /^[a-f0-9]{64}$/.test(row.sha256))) {
    throw new Error("Unexpected pinned native packing tool catalog");
  }
  const stat = existingEntry(output);
  if (stat) {
    checkBuild(isPlainDirectory(stat) && fs.realpathSync(output) === output &&
      hasBuildDirectoryEntries(output, [ "upx", "upx.tar.xz" ]),
    "Packing tool cache is unknown or incomplete; preserve it for diagnosis");
    admitPackingFile(path.join(output, "upx.tar.xz"), packingToolCatalog.archive); admitPackingFile(path.join(output, "upx"), packingToolCatalog.executable);
    fs.accessSync(path.join(output, "upx"), fs.constants.X_OK);
    return { upx: path.join(output, "upx"), upxSha256: packingToolCatalog.executable.sha256 };
  }
  const partial = fs.mkdtempSync(output + ".partial-"), archive = path.join(partial, "upx.tar.xz"), executable = path.join(partial, "upx");
  /** @param {string} command @param {string[]} args @param {number} timeout @param {number} [stdout] */
  const run = (command, args, timeout, stdout) => {
    const result = spawn(command, args, { env: { ...env, TAR_OPTIONS: "", LC_ALL: "C" }, timeout,
      maxBuffer: 2 << 20, stdio: [ "ignore", stdout ?? "pipe", "pipe" ]});
    checkCommand(result,
      () => `Pinned packing tool acquisition failed: ${command} (exit ${result.status}, signal ${result.signal || "none"})`);
  };
  try {
    // Three retries of at most 120 s each, plus curl's short backoff, fit the 500 s process bound.
    run("curl", [ "--disable", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https", "--max-redirs", "5",
      "--retry", "3", "--retry-all-errors", "--max-time", "120", "--max-filesize", String(packingToolCatalog.archive.bytes),
      "--output", archive, packingToolCatalog.archive.url ], 500000);
    admitPackingFile(archive, packingToolCatalog.archive);
    const fd = fs.openSync(executable, "wx", 0o700);
    try { run("tar", [ "-xOf", archive, "--", packingToolCatalog.executable.member ], 30000, fd); } finally { fs.closeSync(fd); }
    admitPackingFile(executable, packingToolCatalog.executable); admitPackingFile(archive, packingToolCatalog.archive);
    fs.renameSync(partial, output);
  } catch (error) {
    fs.rmSync(partial, { recursive: true, force: true });
    throw error;
  }
  return { upx: path.join(output, "upx"), upxSha256: packingToolCatalog.executable.sha256 };
}


const api = { publishLocalDistribution, runLocalNativeRelease, launchLocalNativeRelease,
  wslText, selectWsl2Distribution, prepareWindowsWslRelease, validWindowsPath, windowsSupportResult,
  controllerReferences, prepareLocalWslNode, buildLocalNativeDistribution, prepareNativePackingTool };
module.exports = api;
