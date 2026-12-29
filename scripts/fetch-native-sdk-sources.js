"use strict";

// Fetch pinned SDK inputs; compilation and extraction stay separate. Vendor binaries are
// explicitly named cohorts, never presented as source-built components.
const fs = require("node:fs"), path = require("node:path"), { spawn, spawnSync } = require("node:child_process"), { createHash } = require("node:crypto");
const { isDeepStrictEqual } = require("node:util");
const { Readable, Transform } = require("node:stream"), { pipeline } = require("node:stream/promises");
const { setTimeout: sleep } = require("node:timers/promises");
const { sdkComponents, sdkSourceEnvironment } = require("./prepare-native-sdk-sources");
const { isPlainFile, isPlainDirectory, checkBuild, checkFields, hasExactBuildFields, fileHash, scriptIdentity,
  sourceInputs, readAtMost, readBuildText, isSha256, isRecord, sha256Text, writeJsonExclusive, safeAbsolutePath, sameIdentity,
  runProducerCli, freezeTree } = require("./build-source-inputs");
const { ioPins } = require("./build-native-io");
const { archiveName: llvmArchiveName, archiveSha256: llvmArchiveSha256 } = require("./native-llvm-sdk");
const { opensslPin, opensslBuildRecipe } = require("./build-native-openssl");
const { zstdPin, zstdBuildRecipe } = require("./build-native-zstd");
const { linuxSysrootPackages, linuxSysrootRelease, linuxSysrootOrigins } = require("./native-linux-sysroot");
const { libdrmPin, libdrmBuildRecipe } = require("./build-native-libdrm");

const { selectPin, selectPins } = require("./pins"), git = selectPins("git"), repo = path.resolve(__dirname, "..");
const origins = /** @type {Readonly<Record<keyof typeof git, string>>} */ (Object.freeze(Object.fromEntries(
  Object.entries(git).map(([ name, pin ]) => [ name, pin.url ]))));
const ioArchiveUrls = Object.freeze({ libuv: selectPin("archives", "libuv").url, zlib: selectPin("archives", "zlib").url });
const ioArchiveOrigins = Object.freeze({ libuv: [ "https://dist.libuv.org" ],
  zlib: [ "https://github.com", "https://release-assets.githubusercontent.com" ]});
const maxIoArchiveBytes = 128 << 20, maxArchiveRedirects = 3;
const buildArchiveUrls = Object.freeze({ llvm: selectPin("archives", "llvm").url, openssl: selectPin("archives", "openssl").url });
const buildArchiveOrigins = Object.freeze([ "https://github.com", "https://release-assets.githubusercontent.com" ]);
const maxBuildArchiveBytes = 192 << 20, buildArchiveTimeoutMs = 10 * 60 * 1000;
const maxWindowsOpenSslArchiveBytes = 128 << 20;
const zstdArchiveUrl = selectPin("archives", "zstd").url;
const maxZstdArchiveBytes = 16 << 20;
const maxSysrootArchiveBytes = 8 << 20;
const nvrtcArchiveOrigin = "https://developer.download.nvidia.com", maxNvrtcArchiveBytes = 320 << 20;
const windowsHostOrigin = "https://download.visualstudio.microsoft.com", maxWindowsHostArchiveBytes = 64 << 20;
// A transient network error, 429 or 5xx is retried after these delays; pinned hashes are never retried into success.
const archiveRetryDelaysMs = Object.freeze([ 2000, 8000 ]), gitFetchAttempts = 3;
/** @type {WeakSet<object>} */ const transientErrors = new WeakSet();

/** Mark an error as a transient network failure. @param {unknown} error */
function transient(error) {
  const marked = error instanceof Error ? error : new Error(String(error));
  transientErrors.add(marked);
  return marked;
}
const windowsHostLock = /** @type {WindowsHostSdkLock} */ (require("../runtime/windows-host-sdk.json"));

/** @typedef {{libuv: {directory: string, sha256: string}, zlib: {directory: string, sha256: string}}} IoArchivePins */
/** @typedef {Pick<Response, "status" | "url" | "body"> & {headers: Pick<Headers, "get">}} IoFetchResponse */
/** @typedef {(url: string, options: {redirect: "manual", signal: AbortSignal}) => Promise<IoFetchResponse>} IoArchiveFetch */
/** @typedef {Record<string, {sha256: string}>} ArchiveHashes */
/** @typedef {Record<string, {fileName: string, url: string, origins: readonly string[]}>} ArchiveSpecs */
/** @typedef {ReturnType<typeof ioSourceRecipe>} ArchiveRecipe */
/** @typedef {{target: string, sourceLabel: string, archiveLabel: string, specs: ArchiveSpecs, pins: ArchiveHashes,
 * maxBytes: number, timeoutMs: number, recipeFor: () => ArchiveRecipe, pinSnapshot: () => string, fetchImpl: IoArchiveFetch,
 * retryDelaysMs?: readonly number[]}} PinnedArchiveCohort */
/** @typedef {"llvm" | "openssl"} BuildArchiveName */
/** @typedef {"linux" | "windows" | "compiler" | "hermes" | "acpp" | "rocm"} GitSourceTarget */
/** @typedef {{version: number, target: string, status: string, networked: boolean, buildOnly: boolean, compiled: boolean,
 * publicationQualified: boolean, fetcherSha256: string, recipe: {sha256: string, files: Record<string, string>},
 * archives: Record<string, {path: string, url: string, sha256: string, bytes: number}>}} BuildArchiveReceipt */
/** Hermes/ACPP/ROCm remain separate Git cohorts because their producer inputs differ from DPC++.
 * Load each admission module only for its explicit source-fetch target.
 * @param {GitSourceTarget} target
 * @returns {Record<string, {revision: string, patches: string[]}>} */
function gitSourceComponents(target) {
  if (target === "hermes") {
    return { hermes: { revision: git.hermes.revision, patches: [ "hermes-host-rejections.patch", "hermes-clang-cl.patch" ]}};
  }
  if (target === "acpp") {
    return { acpp: { revision: git.acpp.revision, patches: [ "adaptivecpp-static.patch", "adaptivecpp-jit.patch" ]}};
  }
  if (target === "rocm") {
    const { patches } = require("./build-native-comgr-sdk");
    return { rocmLlvm: { revision: git.rocmLlvm.revision, patches: patches.map(file => path.basename(file)) },
      clr: { revision: git.clr.revision, patches: []}, hip: { revision: git.hip.revision, patches: []},
      rocr: { revision: git.rocr.revision, patches: []}};
  }
  return sdkComponents(target);
}

/** @param {GitSourceTarget} target */
function sourceRecipe(target) {
  const components = gitSourceComponents(target);
  let producers;
  if (target === "hermes") { producers = [ "scripts/build-native-hermes.js" ]; } else if (target === "acpp") {
    producers = [ "scripts/build-native-sycl-sdk.js", "scripts/prepare-native-sdk-sources.js", "scripts/native-sycl-inputs.js", "scripts/native-hcf.js", "scripts/native-jit-link.js",
      "scripts/native-audit.js", "scripts/native-resources.js" ];
  } else if (target === "rocm") {
    producers = [ "scripts/build-native-comgr-sdk.js", "scripts/build-native-rocm-host-runtime.js", "scripts/build-native-rocm-resources.js",
      "scripts/build-native-sycl-sdk.js", "scripts/native-sycl-inputs.js", "scripts/native-hcf.js", "scripts/native-audit.js" ];
  } else { producers = [ "scripts/prepare-native-sdk-sources.js", "scripts/native-dpcpp-pins.js" ]; }
  const files = [ ...producers, "scripts/build-source-inputs.js", "scripts/build-environment.js",
    ...new Set(Object.values(components).flatMap(component => component.patches.map(name => "runtime/" + name))) ];
  return sourceInputs(repo, [], files);
}

/** @param {string} file */
function executableGit(file) {
  try { if (!path.isAbsolute(file) || !fs.statSync(file).isFile()) { return false; } fs.accessSync(file, fs.constants.X_OK); return true; } catch { return false; }
}

/** @param {string} git @param {string[]} args @param {NodeJS.ProcessEnv} env @param {string} log @param {number} deadline @returns {Promise<void>} */
function runGit(git, args, env, log, deadline) {
  return new Promise((resolve, reject) => {
    const remaining = deadline - Date.now();
    if (remaining <= 0) { reject(new Error("10 minute SDK source component deadline exceeded")); return; }
    const fd = fs.openSync(log, "a"), child = spawn(git, args, { env, detached: true, stdio: [ "ignore", fd, fd ]});
    let timedOut = false, settled = false, killed = false;
    /** @type {number | null | undefined} */ let code;
    /** @type {NodeJS.Signals | null | undefined} */ let signal;
    /** @type {Error | undefined} */ let failure;
    /** @type {NodeJS.Timeout | undefined} */ let killTimer;
    const settle = () => {
      if (settled || (!failure && code === undefined) || (timedOut && !killed)) { return; }
      settled = true; clearTimeout(timer); if (!timedOut) { clearTimeout(killTimer); } fs.closeSync(fd);
      if (failure) { reject(failure); return; }
      if (timedOut || code !== 0) { reject(new Error(timedOut ? "10 minute SDK source component deadline exceeded" : `git failed (${code ?? signal}); log: ${log}`)); return; }
      resolve();
    };
    const timer = setTimeout(() => {
      timedOut = true;
      try { if (child.pid) { process.kill(-child.pid, "SIGTERM"); } else { child.kill("SIGTERM"); } } catch { child.kill("SIGTERM"); }
      // Keep escalation alive after the Git leader exits; a descendant may ignore TERM.
      killTimer = setTimeout(() => {
        try {
          // detached gives this command a private PGID equal to its PID; signal only while that group exists.
          if (child.pid) { process.kill(-child.pid, 0); process.kill(-child.pid, "SIGKILL"); } else { child.kill("SIGKILL"); }
        } catch (error) { if (Reflect.get(Object(error), "code") !== "ESRCH") { failure = error instanceof Error ? error : new Error("Cannot kill timed-out Git process group"); } }
        killed = true; settle();
      }, 2000);
    }, remaining);
    child.once("error", error => { failure = error; code = null; settle(); });
    child.once("close", (exitCode, exitSignal) => { code = exitCode; signal = exitSignal; settle(); });
  });
}

/** The downloader and its offline consumers must agree on the scope of the evidence.
 * @param {string} target */
function fetchScope(target) {
  return { version: 1, target, status: "PASS", networked: true, buildOnly: true,
    compiled: false, publicationQualified: false };
}

/** @param {string} origin @param {string} revision @param {string} root */
function gitFetchComponent(origin, revision, root) {
  return /** @type {const} */ ({ origin, revision, root, gitDirectory: "bare", shallow: true, partialClone: false });
}

/** Stage complete shallow Git roots for existing offline source consumers.
 * @param {GitSourceTarget} target @param {string} git @param {string} output
 * @param {NodeJS.ProcessEnv} [environment] @param {boolean} [allowNetwork]
 * @param {{run?: typeof runGit, sourceRecipe?: typeof sourceRecipe, retryDelaysMs?: readonly number[]}} [dependencies] */
async function fetchSdkSources(target, git, output, environment = process.env, allowNetwork = false, dependencies = {}) {
  const selected = gitSourceComponents(target), names = /** @type {(keyof typeof origins)[]} */ (Object.keys(selected));
  checkBuild(process.platform === "linux" && environment["MOM_AOT_BUILD_ONLY"] === "1" && allowNetwork,
    "SDK source fetch requires Linux, MOM_AOT_BUILD_ONLY=1, and explicit --allow-network");
  checkBuild(safeAbsolutePath(git, /[\r\n\0]/) && safeAbsolutePath(output, /[\r\n\0]/) &&
    !names.some(name => !origins[name]) && executableGit(git),
  "SDK fetch needs an absolute executable Git and complete pinned origin cohort");
  const parent = fs.realpathSync(path.dirname(output)), destination = path.join(parent, path.basename(output));
  checkBuild(!fs.existsSync(destination) && !(() => {
    try { fs.lstatSync(destination); return true; } catch { return false; }
  })() &&
    destination !== repo && !destination.startsWith(repo + path.sep) && fs.statSync(parent).isDirectory(),
  "SDK source output must be a new absolute directory outside the repository");
  const tool = fs.realpathSync(git), toolHash = fileHash(tool), recipeFor = dependencies.sourceRecipe || sourceRecipe;
  const recipe = recipeFor(target), fetcherHash = scriptIdentity(__filename);
  const env = { ...sdkSourceEnvironment(environment), GIT_TERMINAL_PROMPT: "0", GIT_ALLOW_PROTOCOL: "https" };
  const version = spawnSync(tool, [ "--version" ], { env, encoding: "utf8", timeout: 5000, maxBuffer: 4096 });
  if (version.error || version.status !== 0 || !/^git version \d+\./.test(version.stdout || "")) { throw new Error("SDK fetch tool is not a working Git executable"); }
  const run = dependencies.run || runGit, retryDelaysMs = dependencies.retryDelaysMs || archiveRetryDelaysMs;
  fs.mkdirSync(destination); fs.mkdirSync(path.join(destination, "roots")); fs.mkdirSync(path.join(destination, "logs"));
  const template = path.join(destination, ".empty-git-template"); fs.mkdirSync(template);
  /** @type {Record<string, string>} */ const roots = {};
  /** @type {Record<string, ReturnType<typeof gitFetchComponent>>} */ const fetched = {};
  let next = 0, stopped = false;
  /** @type {string[]} */ const failures = [];
  /** @param {keyof typeof origins} name */
  async function one(name) {
    const component = selected[name], origin = origins[name];
    if (!component) { throw new Error("SDK source cohort changed during fetch: " + name); }
    const revision = component.revision, root = path.join(destination, "roots", name), log = path.join(destination, "logs", name + ".log"), deadline = Date.now() + 600000;
    fs.mkdirSync(root); roots[name] = root;
    const gitRun = (/** @type {string[]} */ args) => run(tool, args, env, log, deadline);
    if (fs.readdirSync(template).length) { throw new Error("Git template directory changed during SDK fetch"); }
    await gitRun([ "init", "--bare", `--template=${template}`, "--quiet", root ]);
    await gitRun([ "-C", root, "remote", "add", "origin", origin ]);
    // Only the network step is retried; the fetched revision is still checked below.
    for (let attempt = 1; ; attempt++) {
      try {
        await gitRun([ "-C", root, "fetch", "--depth=1", "--no-tags", "--no-recurse-submodules", "origin", revision ]);
        break;
      } catch (error) {
        if (attempt >= gitFetchAttempts || Date.now() >= deadline) { throw error; }
        console.error("[native-sdk] Git fetch retry " + attempt + " after a failure: " + name);
        await sleep(retryDelaysMs[attempt - 1] ?? 0);
      }
    }
    await gitRun([ "-C", root, "cat-file", "-e", revision + "^{commit}" ]);
    // FETCH_HEAD alone is not cloned by Git-aware SDK producers. Keep the pinned commit
    // reachable (also safe from Git GC) and make a normal offline clone transfer it.
    await gitRun([ "-C", root, "update-ref", "refs/heads/mom-native-source", revision ]);
    await gitRun([ "-C", root, "symbolic-ref", "HEAD", "refs/heads/mom-native-source" ]);
    await gitRun([ "-C", root, "fsck", "--connectivity-only", "--no-reflogs" ]);
    const config = readBuildText(path.join(root, "config"), 65536), remote = config.match(/\[remote "origin"\]([\s\S]*?)(?=\n\[|$)/)?.[1];
    checkBuild(/\[core\][\s\S]*?\bbare\s*=\s*true/i.test(config) && remote?.match(/^\s*url\s*=\s*(.*?)\s*$/m)?.[1] === origin &&
      !/partialclone|promisor/i.test(config) && fs.existsSync(path.join(root, "shallow")) &&
      !fs.readdirSync(path.join(root, "objects", "pack")).some(file => file.endsWith(".promisor")),
    "Fetched SDK Git root is not complete, shallow, and non-promisor: " + name);
    fetched[name] = gitFetchComponent(origin, revision, root);
  }
  async function worker() {
    while (!stopped) {
      const index = next++;
      if (index >= names.length) { return; }
      const name = names[index];
      if (!name) { return; }
      try { await one(name); } catch (error) { failures.push(error instanceof Error ? error.message : "SDK source fetch failed"); stopped = true; }
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, names.length) }, () => worker()));
  if (failures.length) { throw new Error(failures.join("\n")); }
  checkBuild(fileHash(tool) === toolHash && scriptIdentity(__filename) === fetcherHash &&
    JSON.stringify(recipeFor(target)) === JSON.stringify(recipe) &&
    !names.some(name => fetched[name]?.revision !== selected[name]?.revision),
  "Git tool, SDK source pins, or preparation recipe changed during fetch");
  const provenance = { ...fetchScope(target),
    git: { path: tool, sha256: toolHash }, fetcherSha256: fetcherHash,
    recipe: { sha256: sha256Text(JSON.stringify(recipe)), files: recipe.graph }, components: fetched };
  writeJsonExclusive(path.join(destination, "roots.json"), roots);
  writeJsonExclusive(path.join(destination, "fetch.json"), provenance);
  return provenance;
}

/** Archive leaf names must also be ordinary files on Windows, not DOS device aliases.
 * @param {unknown} value @param {number} [maximum] @returns {value is string} */
function archiveLeaf(value, maximum = 255) {
  return typeof value === "string" && value.length <= maximum && /^[A-Za-z0-9][A-Za-z0-9._+-]*$/.test(value) &&
    !/[. ]$/.test(value) && !/^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i.test(value);
}

/** One bounded, no-clobber acquisition path for maintained, pinned archive cohorts.
 * This trusted-code API is not a validator for arbitrary cohort JSON: callers must supply the
 * official URLs/origin allowlist, content hashes, limits, and recipe from maintained code.
 * @param {string} output @param {NodeJS.ProcessEnv} environment @param {boolean} allowNetwork
 * @param {PinnedArchiveCohort} cohort */
async function fetchArchiveCohort(output, environment, allowNetwork, cohort) {
  const { target, sourceLabel, archiveLabel, specs, pins, maxBytes, timeoutMs, recipeFor, pinSnapshot, fetchImpl,
    retryDelaysMs = archiveRetryDelaysMs } = cohort;
  checkBuild([ "linux", "win32" ].includes(process.platform) && environment["MOM_AOT_BUILD_ONLY"] === "1" && allowNetwork,
    sourceLabel + " fetch requires Linux/Windows, MOM_AOT_BUILD_ONLY=1, and explicit --allow-network");
  const outputError = sourceLabel + " output must be a new absolute directory outside the repository";
  checkBuild(safeAbsolutePath(output, /[\r\n\0]/), outputError);
  const parent = fs.realpathSync(path.dirname(output)), destination = path.join(parent, path.basename(output));
  if (destination !== path.resolve(output) || destination === repo || destination.startsWith(repo + path.sep) ||
      (() => { try { fs.lstatSync(destination); return true; } catch { return false; } })() || !fs.statSync(parent).isDirectory()) { throw new Error(outputError); }
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1 || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1) {
    throw new Error(sourceLabel + " fetch limits are invalid");
  }
  if (typeof fetchImpl !== "function") { throw new Error(sourceLabel + " fetch needs the built-in HTTPS fetch implementation"); }
  const names = Object.keys(specs).sort();
  const fileNames = names.map(name => specs[name]?.fileName);
  checkBuild(names.length && hasExactBuildFields(pins, names) && !names.some(name =>
    !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(name) || !isSha256(pins[name]?.sha256) ||
    !archiveLeaf(specs[name]?.fileName) || typeof specs[name]?.url !== "string" || !specs[name].url ||
    !Array.isArray(specs[name]?.origins) || specs[name].origins.length === 0 ||
    specs[name].origins.some(origin => typeof origin !== "string")),
  archiveLabel + " fetch needs its exact pinned archive cohort");
  checkBuild(new Set(fileNames.map(name => name?.toLowerCase())).size === fileNames.length,
    archiveLabel + " archive filenames must be unique safe leaf names");
  const initialSpecs = JSON.stringify(specs), initialPins = pinSnapshot();
  const recipe = recipeFor(), recipeJson = JSON.stringify(recipe), fetcherHash = scriptIdentity(__filename);
  fs.mkdirSync(destination, { mode: 0o700 });
  let staging = "";
  /** @type {Array<{path: string, dev: number, ino: number}>} */ const promoted = [];
  /** @type {Record<string, {path: string, url: string, sha256: string, bytes: number}>} */ const archives = {};
  /** @param {string} file @param {number} dev @param {number} ino */
  function unlinkIfOwned(file, dev, ino) {
    try {
      const stat = fs.lstatSync(file);
      if (isPlainFile(stat) && stat.dev === dev && stat.ino === ino) { fs.unlinkSync(file); }
    } catch (error) { if (Reflect.get(Object(error), "code") !== "ENOENT") { throw error; } }
  }
  try {
    staging = fs.mkdtempSync(path.join(destination, ".download-"));
    for (const name of names) {
      const pin = pins[name], spec = specs[name];
      if (!pin || !spec) { throw new Error(archiveLabel + " cohort changed during fetch: " + name); }
      const url = spec.url, parsed = new URL(url), approvedOrigins = spec.origins;
      if (parsed.protocol !== "https:" || !approvedOrigins?.includes(parsed.origin) || approvedOrigins.some(origin => {
        try { const candidate = new URL(origin); return candidate.protocol !== "https:" || candidate.origin !== origin; } catch { return true; }
      })) { throw new Error(archiveLabel + " URL is outside the approved HTTPS origins: " + name); }
      const controller = new AbortController(), timer = setTimeout(() => controller.abort(), timeoutMs);
      const temporary = path.join(staging, spec.fileName), finalPath = path.join(destination, spec.fileName);
      /** Download one attempt into the staging file; only network failures, 429 and 5xx are marked transient. */
      const attempt = async () => {
        let current = parsed;
        for (let redirects = 0; ; redirects++) {
          const response = await fetchImpl(current.href, { redirect: "manual", signal: controller.signal }).catch(error => { throw transient(error); });
          if (response.status >= 300 && response.status < 400) {
            const location = response.headers?.get("location");
            try { await response.body?.cancel(); } catch { /* discard an untrusted redirect body */ }
            if (!location || redirects >= maxArchiveRedirects) { throw new Error(archiveLabel + " redirect is missing or excessive: " + name); }
            const next = new URL(location, current);
            checkBuild(next.protocol === "https:" && approvedOrigins.includes(next.origin),
              archiveLabel + " redirect left its approved HTTPS origin: " + name);
            current = next;
            continue;
          }
          if (response.status !== 200 || !response.body) {
            try { await response.body?.cancel(); } catch { /* discard an invalid response body */ }
            const error = new Error(archiveLabel + " download did not return a complete response: " + name + " (HTTP " + response.status + ")");
            throw response.status === 429 || response.status >= 500 ? transient(error) : error;
          }
          if (typeof response.url !== "string" || !response.url || !approvedOrigins.includes(new URL(response.url).origin)) {
            try { await response.body.cancel(); } catch { /* discard an untrusted response body */ }
            throw new Error(archiveLabel + " response left its approved HTTPS origin: " + name);
          }
          const contentLength = response.headers?.get("content-length");
          if (contentLength !== null && contentLength !== undefined) {
            if (!/^(0|[1-9][0-9]*)$/.test(contentLength) || !Number.isSafeInteger(Number(contentLength))) {
              try { await response.body.cancel(); } catch { /* discard a response with invalid metadata */ }
              throw new Error(archiveLabel + " has an invalid Content-Length: " + name);
            }
            if (Number(contentLength) > maxBytes) {
              try { await response.body.cancel(); } catch { /* discard an oversized response */ }
              throw new Error(archiveLabel + " exceeds its configured archive bound: " + name);
            }
          }
          const hash = createHash("sha256"), oversized = new Error(archiveLabel + " exceeds its configured archive bound: " + name);
          let bytes = 0;
          const limiter = new Transform({ transform(chunk, _encoding, callback) {
            bytes += chunk.length;
            if (bytes > maxBytes) { callback(oversized); return; }
            hash.update(chunk); callback(null, chunk);
          } });
          await pipeline(Readable.fromWeb(response.body), limiter, fs.createWriteStream(temporary, { flags: "wx", mode: 0o600 }),
            { signal: controller.signal }).catch(error => { throw error === oversized ? error : transient(error); });
          const sha256 = hash.digest("hex");
          if (sha256 !== pin.sha256) {
            throw new Error(archiveLabel + " SHA256 differs from its pinned original: " + name +
              " (expected SHA256 " + pin.sha256 + ", actual SHA256 " + sha256 + ", downloaded " + bytes + " bytes)");
          }
          fs.chmodSync(temporary, 0o444);
          fs.linkSync(temporary, finalPath); // Atomic no-clobber promotion within the new output directory.
          const stat = fs.lstatSync(finalPath);
          promoted.push({ path: finalPath, dev: stat.dev, ino: stat.ino });
          fs.unlinkSync(temporary);
          if (!isPlainFile(stat) || (stat.mode & 0o222) !== 0) { throw new Error("Promoted " + archiveLabel + " is not read-only: " + name); }
          return { path: finalPath, url, sha256, bytes };
        }
      };
      try {
        for (let retry = 0; ; retry++) {
          try {
            archives[name] = await attempt();
            break;
          } catch (error) {
            fs.rmSync(temporary, { force: true });
            const delay = retryDelaysMs[retry];
            if (controller.signal.aborted || delay === undefined || !transientErrors.has(Object(error))) {
              throw error;
            }
            console.error("[native-sdk] " + archiveLabel + " retry " + (retry + 1) + " after a transient failure: " + name);
            await sleep(delay, undefined, { signal: controller.signal });
          }
        }
      } catch (error) {
        if (controller.signal.aborted) { throw new Error(archiveLabel + " component deadline exceeded: " + name, { cause: error }); }
        throw error;
      } finally { clearTimeout(timer); }
    }
    checkBuild(scriptIdentity(__filename) === fetcherHash && JSON.stringify(specs) === initialSpecs &&
      JSON.stringify(recipeFor()) === recipeJson && pinSnapshot() === initialPins,
    archiveLabel + " fetcher, pins, or recipe changed during download");
    const provenance = { ...fetchScope(target),
      fetcherSha256: fetcherHash, recipe: { sha256: sha256Text(recipeJson), files: recipe.graph }, archives };
    const receipt = path.join(staging, "fetch.json"), receiptTarget = path.join(destination, "fetch.json");
    writeJsonExclusive(receipt, provenance, 0o600);
    fs.chmodSync(receipt, 0o444); fs.linkSync(receipt, receiptTarget);
    const receiptStat = fs.lstatSync(receiptTarget);
    promoted.push({ path: receiptTarget, dev: receiptStat.dev, ino: receiptStat.ino });
    if (!isPlainFile(receiptStat) || (receiptStat.mode & 0o222) !== 0) { throw new Error(archiveLabel + " fetch receipt is not read-only"); }
    fs.rmSync(staging, { recursive: true });
    return provenance;
  } catch (error) {
    if (staging) { try { fs.rmSync(staging, { recursive: true, force: true }); } catch { /* retain the original download error */ } }
    for (const file of promoted.reverse()) {
      try { unlinkIfOwned(file.path, file.dev, file.ino); } catch { /* do not mask the fetch failure */ }
    }
    try { fs.rmdirSync(destination); } catch { /* preserve anything not created by this fetch */ }
    throw error;
  }
}

/** @param {{maxBytes?: number | undefined, timeoutMs?: number | undefined}} options @param {number} bytes @param {number} timeout @param {string} label */
function archiveLimits(options, bytes, timeout, label) {
  const maxBytes = options.maxBytes ?? bytes, timeoutMs = options.timeoutMs ?? timeout;
  checkBuild(Number.isSafeInteger(maxBytes) && maxBytes >= 1 && maxBytes <= bytes &&
    Number.isSafeInteger(timeoutMs) && timeoutMs >= 1 && timeoutMs <= timeout,
  label + " limits may only be narrowed from their production bounds");
  return { maxBytes, timeoutMs };
}

/** Validate optional fixture-only digest overrides against a fixed archive catalog.
 * @template {Record<string, {fileName: string, sha256: string, url: string}>} T
 * @param {T} canonical @param {ArchiveHashes | undefined} hashes @param {string} message @returns {T} */
function catalogWithHashes(canonical, hashes, message) {
  if (!hashes) { return canonical; }
  const names = Object.keys(canonical).sort();
  checkBuild(hasExactBuildFields(hashes, names) && names.every(name => isSha256(hashes[name]?.sha256)), message);
  return /** @type {T} */ (Object.fromEntries(names.map(name => [ name, { ...canonical[name], sha256: hashes[name]?.sha256 || "" }])));
}

/** Keep the small I/O archive cohort separate from Git-root fetching. Test seams may
 * narrow limits and supply fixture hashes but cannot alter archive names or origins.
 * @param {string} output @param {NodeJS.ProcessEnv} [environment] @param {boolean} [allowNetwork]
 * @param {{fetch?: IoArchiveFetch | undefined, pins?: IoArchivePins, maxBytes?: number, timeoutMs?: number,
 *   recipe?: typeof ioSourceRecipe | undefined}} [dependencies] */
async function fetchIoArchives(output, environment = process.env, allowNetwork = false, dependencies = {}) {
  const pins = /** @type {IoArchivePins} */ (dependencies.pins || ioPins), names = /** @type {(keyof IoArchivePins)[]} */ (Object.keys(ioPins).sort());
  checkBuild(pins && hasExactBuildFields(pins, names) && names.every(name =>
    pins[name]?.directory === ioPins[name]?.directory && isSha256(pins[name]?.sha256)),
  "I/O source fetch needs the exact pinned libuv/zlib archive cohort");
  return io.acquire(output, environment, allowNetwork, { ...dependencies, hashes: pins,
    fetch: dependencies.fetch, recipe: dependencies.recipe });
}

/** Acquire only the selected vendor compiler archive cohort, using the existing bounded
 * downloader. This neither installs an SDK nor reruns/restamps existing compiler proofs.
 * @param {"linux" | "windows"} platform @param {string} output @param {NodeJS.ProcessEnv} [environment] @param {boolean} [allowNetwork]
 * @param {{cohort?: "linux" | "windows" | "linux-12.6", fetch?: IoArchiveFetch, hashes?: ArchiveHashes, maxBytes?: number, timeoutMs?: number,
 *   recipe?: typeof nvrtcSourceRecipe}} [dependencies] */
async function fetchNvrtcArchives(platform, output, environment = process.env, allowNetwork = false, dependencies = {}) {
  return nvrtcSource(platform, dependencies.cohort).acquire(output, environment, allowNetwork, dependencies);
}

/** Keep OS-specific compiler pins distinct. Only fixture digests may be substituted;
 * archive names and official URLs are always canonical. The probe is lazy-loaded so
 * ordinary source fetches do not acquire the native runtime dependency graph.
 * @param {"linux" | "windows"} platform @param {ArchiveHashes} [hashes] @param {"linux" | "windows" | "linux-12.6"} [cohort]
 * @returns {Record<string, {fileName: string, sha256: string, url: string}>} */
function nvrtcArchiveCatalog(platform, hashes, cohort = platform) {
  checkBuild(platform === "linux" || platform === "windows", "NVRTC vendor input target must be linux or windows");
  const { nvrtcCohortInfo } = require("./probe-static-nvrtc"), pins = nvrtcCohortInfo(platform, cohort),
    canonical = Object.fromEntries(Object.entries(pins.archives).map(([ name, pin ]) => [ name, { ...pin,
      url: `${nvrtcArchiveOrigin}/compute/cuda/redist/${name === "nvrtc" ? "cuda_nvrtc" : "libnvptxcompiler"}/${platform}-x86_64/${pin.fileName}` }]));
  return catalogWithHashes(canonical, hashes, "NVRTC vendor fetch needs the exact pinned compiler archive cohort");
}

/** Canonical source archive cohort; test seams may replace digests but not names or URLs.
 * @param {ArchiveHashes} [hashes] @returns {Record<BuildArchiveName, {fileName: string, sha256: string, url: string}>} */
function buildArchiveCatalog(hashes) {
  return catalogWithHashes({
    llvm: { fileName: llvmArchiveName, sha256: llvmArchiveSha256, url: buildArchiveUrls.llvm },
    openssl: { fileName: "openssl-" + opensslPin.version + ".tar.gz", sha256: opensslPin.sha256, url: buildArchiveUrls.openssl },
  }, hashes, "Native SDK source fetch needs the exact pinned LLVM/OpenSSL archive cohort");
}

/** Preserve the original Windows OpenSSL cohort while allowing fixture-only digest substitution.
 * @param {ArchiveHashes} [hashes] */
function windowsOpenSslArchiveCatalog(hashes) {
  return catalogWithHashes({ openssl: { fileName: "openssl-" + opensslPin.version + ".tar.gz", sha256: opensslPin.sha256,
    url: buildArchiveUrls.openssl }}, hashes, "Windows OpenSSL source fetch needs its exact pinned archive cohort");
}

/** Share the canonical I/O names and origins between acquisition and offline admission.
 * Fixture hashes may differ, but never the cohort, filenames or origins.
 * @param {ArchiveHashes} [hashes] */
function ioArchiveCatalog(hashes) {
  const names = /** @type {(keyof IoArchivePins)[]} */ (Object.keys(ioPins).sort()),
    canonical = Object.fromEntries(names.map(name => [ name, { fileName: ioPins[name].directory + ".tar.gz",
      sha256: ioPins[name].sha256, url: ioArchiveUrls[name] }]));
  return catalogWithHashes(canonical, hashes, "I/O source fetch needs the exact pinned libuv/zlib archive cohort");
}

/** All archive cohorts use the same bounded receipt, identity and race checks. Keep this
 * with acquisition rather than duplicating its contract in each CI consumer.
 * @param {string} output @param {string} target
 * @param {Record<string, {fileName: string, sha256: string, url: string}>} catalog
 * @param {typeof buildSourceRecipe} recipeFor @param {number} maximum
 * @returns {BuildArchiveReceipt} */
function verifyArchiveCohort(output, target, catalog, recipeFor, maximum) {
  checkBuild(safeAbsolutePath(output, /[\r\n\0]/), "Native SDK source verification needs an absolute output directory");
  const directory = path.resolve(output), directoryStat = fs.lstatSync(directory, { bigint: true });
  if (!isPlainDirectory(directoryStat)) { throw new Error("Native SDK source output must be a real directory"); }
  const canonicalDirectory = fs.realpathSync(directory);
  checkBuild(canonicalDirectory === directory && directory !== repo && !directory.startsWith(repo + path.sep),
    "Native SDK source output must be canonical and outside the repository");
  const entries = Object.entries(catalog).sort(([ left ], [ right ]) => left.localeCompare(right)), names = entries.map(([ name ]) => name);
  const expectedFiles = [ "fetch.json", ...entries.map(([ , item ]) => item.fileName) ].sort();
  checkBuild(isDeepStrictEqual(fs.readdirSync(directory).sort(), expectedFiles),
    "Native SDK source output must contain only its receipt and pinned archive cohort");

  const receiptPath = path.join(directory, "fetch.json"), verifiedReceipt = readReadonlyArchiveReceipt(receiptPath), receipt = verifiedReceipt.receipt;
  checkFields(receipt, fetchScope(target),
    "Native SDK source receipt is not a valid build-only, unpublished acquisition");
  // This records the historical downloader, not archive identity. Unrelated acquisition changes
  // must not invalidate immutable sources: current URLs, pins, recipe and actual bytes are checked
  // below. Preserve the original receipt; its self-reported provenance is not authentication.
  checkBuild(isSha256(receipt.fetcherSha256), "Native SDK source receipt has invalid fetcher provenance");
  // Builder fingerprints describe acquisition history, not immutable archive identity.
  // Current URLs/pins and actual bytes below are authoritative; compiled SDK receipts
  // separately require current build recipes. Validate metadata without restamping it.
  const recipe = recipeFor(), graph = receipt.recipe?.files;
  checkBuild(isRecord(graph) &&
    isDeepStrictEqual(Object.keys(graph).sort(), Object.keys(recipe.graph).sort()) &&
    !Object.values(graph).some(value => !isSha256(value)) &&
    receipt.recipe.sha256 === sha256Text(JSON.stringify({ files: {}, graph })),
  "Native SDK source receipt has stale builder recipe provenance");
  checkBuild(receipt.archives && hasExactBuildFields(receipt.archives, names),
    "Native SDK source receipt has an incomplete archive cohort");

  /** @type {[string, import("node:fs").BigIntStats, string][]} */
  const snapshots = [[ receiptPath, verifiedReceipt.snapshot, "fetch receipt" ]];
  for (const [ name, expected ] of entries) {
    const archive = receipt.archives[name], file = path.join(canonicalDirectory, expected.fileName);
    const before = readonlyArchiveStat(file, name, maximum);
    checkBuild(archive && archive.path === file && archive.url === expected.url && archive.sha256 === expected.sha256 &&
      Number.isSafeInteger(archive.bytes) && BigInt(archive.bytes) === before.size,
    "Native SDK source receipt metadata does not match the pinned " + name + " archive");
    if (fileHash(file) !== expected.sha256) { throw new Error("Native SDK source archive digest differs from its pin: " + name); }
    checkBuild(sameIdentity(before, readonlyArchiveStat(file, name, maximum)),
      "Native SDK source archive changed during verification: " + name);
    snapshots.push([ file, before, name ]);
  }
  for (const [ file, snapshot, label ] of snapshots) {
    checkBuild(sameIdentity(snapshot, readonlyArchiveStat(file, label, maximum)),
      "Native SDK source " + label + " changed during verification");
  }
  const directoryAfter = fs.lstatSync(directory, { bigint: true });
  checkBuild(isPlainDirectory(directoryAfter) && sameIdentity(directoryStat, directoryAfter) &&
    isDeepStrictEqual(fs.readdirSync(directory).sort(), expectedFiles),
  "Native SDK source output changed during verification");
  return receipt;
}

/** Read-only original-input admission, not SDK build or redistribution qualification.
 * @param {"linux" | "windows"} platform @param {string} output
 * @param {{cohort?: "linux" | "windows" | "linux-12.6", hashes?: ArchiveHashes, recipe?: typeof nvrtcSourceRecipe}} [dependencies] */
function verifyNvrtcArchives(platform, output, dependencies = {}) {
  return nvrtcSource(platform, dependencies.cohort).verify(output, dependencies);
}

/** A Windows host-SDK archive is a payload selected from the pinned VS catalog. */
/** @typedef {{id: string, version: string, fileName: string, vendorFileName: string, url: string,
 * sha256: string, format: "vsix" | "msi", declaredBytes: number, maxBytes: number}} WindowsHostPackage */
/** @typedef {{id: string, version: string, fileName: string, vendorFileName: string, url: string, sha256: string,
 * format: "cab", declaredBytes: number, maxBytes: number, msiKey: string, diskId: string}} WindowsHostCabinet */
/** @typedef {{version: 1, target: "windows-host", sourceCatalog: {sha256: string, bytes: number, productBuild: string,
 * productDisplayVersion: string, publisherAuthenticated: false, channelCatalogBindingVerified: false}, roots: string[],
 * packages: Record<string, WindowsHostPackage>, selections: Array<{package: string, sourcePrefix: string,
 * destinationPrefix: string, kind: "tree" | "file"}>, msiCabinets: Record<string, Array<{diskId: string, cabinet: string}>>,
 * cabinets: Record<string, WindowsHostCabinet>}} WindowsHostSdkLock */

/** @param {string} value */
function safeRelativeSdkPath(value) {
  return typeof value === "string" && value.length > 0 && value.length <= 512 && !/[\\\r\n\0:]/.test(value) &&
    !value.startsWith("/") && value.split("/").every(part => part && part !== "." && part !== "..");
}

/** Validate the maintained lock before it can drive URLs, receipt names or output paths. */
function validateWindowsHostSdkLock() {
  const lock = /** @type {WindowsHostSdkLock} */ (windowsHostLock);
  const expectedRoots = [ "sdk/include/ucrt", "sdk/include/shared", "sdk/include/um", "sdk/include/winrt",
    "sdk/lib/ucrt", "sdk/lib/um", "msvc/include", "msvc/lib" ];
  const lockHash = lock?.sourceCatalog?.sha256;
  checkBuild(lock && lock.version === 1 && lock.target === "windows-host" && isSha256(lockHash) &&
    Number.isSafeInteger(lock.sourceCatalog.bytes) && lock.sourceCatalog.bytes >= 1 &&
    lock.sourceCatalog.publisherAuthenticated === false && lock.sourceCatalog.channelCatalogBindingVerified === false &&
    isDeepStrictEqual(lock.roots, expectedRoots) && lock.packages && lock.cabinets && Array.isArray(lock.selections) && lock.msiCabinets,
  "Windows host-SDK lock has invalid metadata or source-root scope");
  const localNames = new Set(), packageKeys = Object.keys(lock.packages), cabinetKeys = Object.keys(lock.cabinets);
  /** @param {string} key @param {WindowsHostPackage | WindowsHostCabinet} row @param {"vsix"|"msi"|"cab"} format */
  function validateArchive(key, row, format) {
    const vendor = row.vendorFileName?.replace(/\\/g, "/");
    checkBuild(/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(key) && row.format === format && archiveLeaf(row.fileName, 128) &&
      vendor && !vendor.startsWith("/") && !vendor.split("/").some(part => !part || part === "." || part === ".." || part.includes(":")) &&
      typeof row.id === "string" && row.id && typeof row.version === "string" && row.version &&
      isSha256(row.sha256) && Number.isSafeInteger(row.declaredBytes) && row.declaredBytes >= 1 &&
      row.maxBytes === maxWindowsHostArchiveBytes && row.declaredBytes <= row.maxBytes,
    "Windows host-SDK archive lock row is malformed: " + key);
    const url = new URL(row.url);
    checkBuild(url.protocol === "https:" && url.origin === windowsHostOrigin && !url.username && !url.password && !url.search && !url.hash,
      "Windows host-SDK archive URL is outside the pinned vendor origin: " + key);
    const localName = row.fileName.toLowerCase();
    if (localNames.has(localName)) { throw new Error("Windows host-SDK archive filename collides: " + row.fileName); }
    localNames.add(localName);
  }
  if (!packageKeys.length || !cabinetKeys.length) { throw new Error("Windows host-SDK archive lock is empty"); }
  for (const [ key, row ] of Object.entries(lock.packages)) {
    if (!row || (row.format !== "vsix" && row.format !== "msi")) { throw new Error("Windows host-SDK package format is invalid: " + key); }
    validateArchive(key, row, row.format);
  }
  const selectedPackages = new Set();
  const selectedRoots = new Set();
  const selectionKeys = new Set();
  for (const selection of lock.selections) {
    checkBuild(selection && lock.packages[selection.package] && safeRelativeSdkPath(selection.sourcePrefix) &&
      safeRelativeSdkPath(selection.destinationPrefix) && (selection.kind === "tree" || selection.kind === "file") &&
      expectedRoots.some(root => selection.destinationPrefix === root || selection.destinationPrefix.startsWith(root + "/")),
    "Windows host-SDK package selection escapes its fixed source roots");
    const signature = [ selection.package, selection.sourcePrefix, selection.destinationPrefix, selection.kind ].join("\0");
    if (selectionKeys.has(signature)) { throw new Error("Windows host-SDK package selection is duplicated"); }
    selectionKeys.add(signature); selectedPackages.add(selection.package);
    selectedRoots.add(expectedRoots.find(root => selection.destinationPrefix === root || selection.destinationPrefix.startsWith(root + "/")));
  }
  checkBuild(!packageKeys.some(key => !selectedPackages.has(key)) && !expectedRoots.some(root => !selectedRoots.has(root)),
    "Windows host-SDK lock selections do not cover every selected package/root");
  const msiKeys = packageKeys.filter(key => lock.packages[key]?.format === "msi").sort();
  checkBuild(isDeepStrictEqual(Object.keys(lock.msiCabinets).sort(), msiKeys),
    "Windows host-SDK lock has an incomplete MSI-to-CAB mapping");
  const relations = new Map();
  for (const msiKey of msiKeys) {
    const msi = lock.packages[msiKey], mediaRows = lock.msiCabinets[msiKey];
    if (!msi || !mediaRows) { throw new Error("Windows host-SDK MSI package mapping is incomplete: " + msiKey); }
    const seenDisks = new Set();
    for (const relation of mediaRows) {
      if (!relation || typeof relation.diskId !== "string" || !/^\d+$/.test(relation.diskId) || seenDisks.has(relation.diskId) ||
          !lock.cabinets[relation.cabinet]) { throw new Error("Windows host-SDK MSI Media relation is malformed: " + msiKey); }
      seenDisks.add(relation.diskId);
      const key = relation.cabinet, cabinet = lock.cabinets[key];
      if (!cabinet || cabinet.msiKey !== msiKey || cabinet.diskId !== relation.diskId || cabinet.id !== msi.id ||
          cabinet.version !== msi.version) { throw new Error("Windows host-SDK CAB does not match its pinned MSI Media row: " + key); }
      relations.set(key, (relations.get(key) || 0) + 1);
    }
    if (!seenDisks.size) { throw new Error("Windows host-SDK MSI has no pinned CAB Media rows: " + msiKey); }
  }
  for (const [ key, row ] of Object.entries(lock.cabinets)) {
    validateArchive(key, row, "cab");
    if (relations.get(key) !== 1) { throw new Error("Windows host-SDK CAB is missing or multiply linked to MSI Media: " + key); }
  }
  return lock;
}

/** Return the immutable package/member selector lock (not an SDK admission receipt).
 * @returns {Readonly<WindowsHostSdkLock>} */
function windowsHostSdkCatalog() { const lock = validateWindowsHostSdkLock(); freezeTree(lock); return lock; }

/** Flatten only the fixed package and CAB rows into the generic immutable-archive contract.
 * Test seams may replace digests only; filenames, URLs and origins stay lock-owned.
 * @param {ArchiveHashes} [hashes]
 * @returns {Record<string, {fileName: string, sha256: string, url: string}>} */
function windowsHostSdkArchiveCatalog(hashes) {
  const lock = windowsHostSdkCatalog(), canonical = Object.fromEntries([
    ...Object.entries(lock.packages).map(([ key, row ]) => [ "package." + key, { fileName: row.fileName, url: row.url, sha256: row.sha256 }]),
    ...Object.entries(lock.cabinets).map(([ key, row ]) => [ "cab." + key, { fileName: row.fileName, url: row.url, sha256: row.sha256 }]),
  ]);
  return catalogWithHashes(canonical, hashes, "Windows host-SDK fetch needs the exact pinned package/CAB cohort");
}

/** Bind this acquisition lock, not its later extraction/build consumers. */
function windowsHostSdkSourceRecipe() {
  return sourceInputs(repo, [], [ "runtime/windows-host-sdk.json", "scripts/build-source-inputs.js" ]);
}

/** @param {string} file @param {string} label @param {number} maximum @returns {import("node:fs").BigIntStats} */
function readonlyArchiveStat(file, label, maximum) {
  const stat = fs.lstatSync(file, { bigint: true });
  checkBuild(isPlainFile(stat) && stat.nlink === 1n && (stat.mode & 0o222n) === 0n &&
    stat.size >= 1n && stat.size <= BigInt(maximum),
  "Native SDK source " + label + " must be a bounded, read-only, single-link regular file");
  return stat;
}

/** Read the small receipt through a no-follow descriptor and reject link or metadata races.
 * @param {string} file @returns {{receipt: BuildArchiveReceipt, snapshot: import("node:fs").BigIntStats}} */
function readReadonlyArchiveReceipt(file) {
  const pathStat = readonlyArchiveStat(file, "fetch receipt", 1 << 20), flags = fs.constants.O_RDONLY | fs.constants.O_NONBLOCK | (fs.constants.O_NOFOLLOW || 0);
  const fd = fs.openSync(file, flags);
  try {
    const before = fs.fstatSync(fd, { bigint: true });
    checkBuild(before.isFile() && sameIdentity(pathStat, before) && before.size >= 1n && before.size <= (1n << 20n),
      "Native SDK source fetch receipt changed before reading");
    const data = readAtMost(fd, Number(before.size) + 1);
    const after = fs.fstatSync(fd, { bigint: true }), pathAfter = readonlyArchiveStat(file, "fetch receipt", 1 << 20);
    checkBuild(BigInt(data.length) === before.size && sameIdentity(before, after) && sameIdentity(before, pathAfter),
      "Native SDK source fetch receipt changed during verification");
    return { receipt: JSON.parse(data.toString("utf8")), snapshot: before };
  } finally { fs.closeSync(fd); }
}

const ioSourceRecipe = () => sourceInputs(repo, [], [ "scripts/build-native-io.js", "scripts/build-source-inputs.js" ]);
const buildSourceRecipe = () => sourceInputs(repo, [], [ "scripts/native-llvm-sdk.js", "scripts/build-native-openssl.js", "scripts/build-source-inputs.js" ]);
const nvrtcSourceRecipe = () => sourceInputs(repo, [], [ "scripts/probe-static-nvrtc.js", "scripts/build-source-inputs.js" ]);
const zstdSourceRecipe = () => zstdBuildRecipe();
const sysrootSourceRecipe = () => sourceInputs(repo, [], [ "scripts/native-linux-sysroot.js", "scripts/build-source-inputs.js" ]);

/** Package files keep their mirrored asset names, keyed by the asset's package stem (libstdcxx-14-dev);
 * fixture seams replace only digests. @param {ArchiveHashes} [hashes]
 * @returns {Record<string, {fileName: string, sha256: string, url: string}>} */
function sysrootArchiveCatalog(hashes) {
  const canonical = Object.fromEntries(linuxSysrootPackages.map(row => [ row.asset.split("_")[0] || "",
    { fileName: row.asset, sha256: row.sha256, url: linuxSysrootRelease + row.asset }]));
  return catalogWithHashes(canonical, hashes, "Linux sysroot fetch needs the exact pinned package cohort");
}

/** @param {ArchiveHashes} [hashes] */
function libdrmArchiveCatalog(hashes) {
  return catalogWithHashes({ libdrm: { fileName: libdrmPin.fileName, sha256: libdrmPin.sha256, url: libdrmPin.url }},
    hashes, "libdrm source fetch needs the exact pinned archive cohort");
}

/** Keep the one-source archive's public name and release URL fixed; fixture seams replace only its digest.
 * @param {ArchiveHashes} [hashes] */
function zstdArchiveCatalog(hashes) {
  return catalogWithHashes({ zstd: { fileName: "zstd-" + zstdPin.version + ".tar.gz", sha256: zstdPin.sha256, url: zstdArchiveUrl }},
    hashes, "zstd source fetch needs the exact pinned archive cohort");
}

/** A catalog and its offline verifier must agree on target, pins, recipe and production cap.
 * Rebuild the catalog per invocation so changes to a fixture or the host lock are still detected.
 * @typedef {{hashes?: ArchiveHashes, recipe?: (() => ArchiveRecipe) | undefined}} VerifyOptions
 * @typedef {VerifyOptions & {fetch?: IoArchiveFetch | undefined, maxBytes?: number, timeoutMs?: number}} FetchOptions
 * @param {{target:string, sourceLabel:string, archiveLabel:string, maxBytes:number,
 * origins:readonly string[] | ((name:string)=>readonly string[]), pinSnapshot?:(options:FetchOptions)=>string,
 * catalog:(hashes?:ArchiveHashes) => Record<string,{fileName:string,sha256:string,url:string}>,
 * recipe:()=>ArchiveRecipe, limits?:"timeout"|"narrow", limitLabel?:string}} policy */
function archiveSource(policy) {
  const { target, sourceLabel, archiveLabel, origins, maxBytes, catalog, recipe, limits, limitLabel } = policy;
  /** @param {VerifyOptions} options */
  const recipeFor = options => limits === "narrow" ? options.recipe || recipe : recipe;

  /** Validation failures must reject the fetch promise even before the first network request.
   * @param {string} output @param {NodeJS.ProcessEnv} [environment] @param {boolean} [allowNetwork]
   * @param {FetchOptions} [options] */
  async function acquire(output, environment = process.env, allowNetwork = false, options = {}) {
    const entries = catalog(options.hashes);
    /** @type {ArchiveHashes} */
    const pins = {};
    /** @type {ArchiveSpecs} */
    const specs = {};
    for (const [ name, item ] of Object.entries(entries)) {
      pins[name] = { sha256: item.sha256 };
      specs[name] = { ...item, origins: typeof origins === "function" ? origins(name) : origins };
    }
    // Windows OpenSSL permits only a shorter timeout. Fixed cohorts ignore all limit overrides.
    let bounds = { maxBytes, timeoutMs: buildArchiveTimeoutMs };
    if (limits === "timeout") {
      bounds = archiveLimits({ timeoutMs: options.timeoutMs }, maxBytes, buildArchiveTimeoutMs,
        sourceLabel + " fetch timeout");
    } else if (limits === "narrow") {
      bounds = archiveLimits({ ...options }, maxBytes, buildArchiveTimeoutMs, limitLabel || sourceLabel + " fetch");
    }
    return fetchArchiveCohort(output, environment, allowNetwork, { target, sourceLabel, archiveLabel, specs, pins,
      ...bounds, recipeFor: recipeFor(options),
      pinSnapshot: () => policy.pinSnapshot ? policy.pinSnapshot(options) : JSON.stringify(pins),
      fetchImpl: options.fetch || globalThis.fetch });
  }

  /** @param {string} output @param {VerifyOptions} [options] */
  function verify(output, options = {}) {
    return verifyArchiveCohort(output, target, catalog(options.hashes), recipeFor(options), maxBytes);
  }
  return { acquire, verify };
}

/** Select the same vendor catalog and bounds at both ends of the handoff.
 * @param {"linux"|"windows"} platform @param {"linux"|"windows"|"linux-12.6"} [cohort] */
function nvrtcSource(platform, cohort = platform) {
  return archiveSource({ target: "nvrtc-" + cohort, sourceLabel: "NVRTC vendor input",
    archiveLabel: "NVRTC vendor archive", origins: [ nvrtcArchiveOrigin ], maxBytes: maxNvrtcArchiveBytes,
    catalog: hashes => nvrtcArchiveCatalog(platform, hashes, cohort), recipe: nvrtcSourceRecipe,
    limits: "narrow", limitLabel: "NVRTC vendor input" });
}

const io = archiveSource({ target: "io", sourceLabel: "I/O source", archiveLabel: "I/O archive",
    origins: name => ioArchiveOrigins[/** @type {keyof IoArchivePins} */ (name)] || [],
    maxBytes: maxIoArchiveBytes, catalog: ioArchiveCatalog, recipe: ioSourceRecipe,
    pinSnapshot: options => JSON.stringify(options.hashes), limits: "narrow" }),
  verifyIoArchives = io.verify;
const build = archiveSource({ target: "build", sourceLabel: "Native SDK source", archiveLabel: "Native SDK source archive",
    catalog: buildArchiveCatalog, origins: buildArchiveOrigins, maxBytes: maxBuildArchiveBytes, recipe: buildSourceRecipe, limits: "narrow" }),
  { acquire: fetchBuildArchives, verify: verifyBuildArchives } = build;
const windowsOpenSsl = archiveSource({ target: "windows-openssl", sourceLabel: "Windows OpenSSL source", archiveLabel: "OpenSSL source archive",
    catalog: windowsOpenSslArchiveCatalog, origins: buildArchiveOrigins, maxBytes: maxWindowsOpenSslArchiveBytes, recipe: opensslBuildRecipe, limits: "timeout" }),
  { acquire: fetchWindowsOpenSslArchives, verify: verifyWindowsOpenSslArchives } = windowsOpenSsl;
const zstd = archiveSource({ target: "zstd", sourceLabel: "zstd source", archiveLabel: "zstd source archive",
    catalog: zstdArchiveCatalog, origins: buildArchiveOrigins, maxBytes: maxZstdArchiveBytes, recipe: zstdSourceRecipe, limits: "narrow" }),
  { acquire: fetchZstdArchive, verify: verifyZstdArchive } = zstd;
const sysroot = archiveSource({ target: "sysroot", sourceLabel: "Linux sysroot input", archiveLabel: "Linux sysroot package",
    catalog: sysrootArchiveCatalog, origins: linuxSysrootOrigins, maxBytes: maxSysrootArchiveBytes, recipe: sysrootSourceRecipe }),
  verifySysrootPackages = sysroot.verify;
const libdrm = archiveSource({ target: "libdrm", sourceLabel: "libdrm source", archiveLabel: "libdrm source archive",
  catalog: libdrmArchiveCatalog, origins: linuxSysrootOrigins, maxBytes: maxSysrootArchiveBytes, recipe: libdrmBuildRecipe });
const windowsHost = archiveSource({ target: "windows-host", sourceLabel: "Windows host-SDK input", archiveLabel: "Windows host-SDK payload",
    catalog: windowsHostSdkArchiveCatalog, origins: [ windowsHostOrigin ], maxBytes: maxWindowsHostArchiveBytes, recipe: windowsHostSdkSourceRecipe }),
  { acquire: fetchWindowsHostSdkArchives, verify: verifyWindowsHostSdkArchives } = windowsHost;

runProducerCli(require.main === module, "SDK source fetch failed", async ([ target = "", first, second, permission, ...extra ]) => {
  // Only these selectors are public. I/O acquisition also validates pinned directory names.
  const archives = new Map([
    [ "build", build ], [ "io", { acquire: fetchIoArchives, verify: io.verify }],
    [ "libdrm", libdrm ], [ "sysroot", sysroot ], [ "windows-host-sdk", windowsHost ], [ "zstd", zstd ],
    [ "nvrtc-linux", nvrtcSource("linux") ], [ "nvrtc-linux-12.6", nvrtcSource("linux", "linux-12.6") ],
    [ "nvrtc-windows", nvrtcSource("windows") ],
  ]);
  const verify = target.startsWith("verify-"), name = verify ? target.slice(7) : target;
  const archive = archives.get(name);
  if (archive) {
    // Offline verification takes only the directory. Fetching also requires an explicit network opt-in.
    if (!first || (verify ? second !== undefined : second !== "--allow-network") || permission !== undefined) {
      const command = name.startsWith("nvrtc-") ? Array.from(archives.keys())
        .filter(key => key.startsWith("nvrtc-")).map(key => verify ? "verify-" + key : key).join("|") : target;
      throw new Error("Usage: fetch-native-sdk-sources.js " + command +
        (verify ? " /absolute/source-output" : " /new/absolute/output --allow-network"));
    }
    if (verify) { archive.verify(first); } else { await archive.acquire(first, process.env, true); }
    console.log(`[native-sdk] ${verify ? "Verified" : "Fetched"} pinned ${name} archives. No extraction or compilation.`);
  } else {
    if (![ "linux", "windows", "compiler", "hermes", "acpp", "rocm" ].includes(target) || !first || !second || permission !== "--allow-network" || extra.length) {
      throw new Error("Usage: fetch-native-sdk-sources.js linux|windows|compiler|hermes|acpp|rocm /absolute/git /new/absolute/output --allow-network" +
        " | <archive> /new/absolute/output --allow-network | verify-<archive> /absolute/source-output. Archives: " +
        Array.from(archives.keys()).join(", "));
    }
    await fetchSdkSources(/** @type {GitSourceTarget} */ (target), first, second, process.env, true);
    console.log(`[native-sdk] Fetched original ${target} Git roots; no source extraction or compilation.`);
  }
});


module.exports = { fetchScope, gitFetchComponent, fetchSdkSources, fetchArchiveCohort, fetchIoArchives, fetchBuildArchives, fetchWindowsOpenSslArchives, fetchNvrtcArchives, fetchWindowsHostSdkArchives,
  verifyBuildArchives, verifyWindowsOpenSslArchives, verifyIoArchives, verifyNvrtcArchives, verifyWindowsHostSdkArchives,
  ioArchiveUrls, buildArchiveUrls, nvrtcArchiveCatalog, zstdArchiveCatalog, origins, runGit, gitSourceComponents, sourceRecipe, ioSourceRecipe, buildSourceRecipe,
  nvrtcSourceRecipe, zstdSourceRecipe, fetchZstdArchive, verifyZstdArchive, windowsHostSdkCatalog, windowsHostSdkArchiveCatalog,
  verifySysrootPackages, sysrootArchiveCatalog, libdrmArchiveCatalog };
