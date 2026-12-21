"use strict";

// The workflow owns the deadline. A phase may spend only its cap or the time left after its reserve.
const fs = require("node:fs"), path = require("node:path"), { appendWorkflowOutputs } = require("./native-ci-job"),
  { sdkComponents } = require("./prepare-native-sdk-sources"),
  { isSha256, readBuildJsonSnapshot, readBuildJson, hasExactBuildFields, writeJsonExclusive } =
    require("./build-source-inputs");
const minute = 60000;

/** @typedef {{cap:number,reserve:number,min:number,reason:string}} Phase */
/** All limits are minutes except the incoming epoch (seconds) and the returned budgets (milliseconds).
 * @param {string} label @param {Record<string,Phase>} stages
 * @param {string} [invalid] @param {string} [expired] */
function jobBudget(label, stages, invalid = label + " stage needs a valid", expired = label + " job") {
  /** @param {string} epoch @param {string} phase @param {number} [now] */
  return (epoch, phase, now = Date.now()) => {
    const step = stages[phase];
    if (!/^\d{10}$/.test(epoch) || !Number.isSafeInteger(now) || now < 0 || !step || !Object.hasOwn(stages, phase)) {
      throw new Error(invalid + " bounded job-start deadline");
    }
    const remainingMs = Number(epoch) * 1000 - now;
    if (!Number.isSafeInteger(remainingMs) || remainingMs <= 0 || remainingMs > 60 * minute) {
      throw new Error(expired + " deadline is expired or exceeds the 60-minute job bound");
    }
    if (remainingMs < step.min * minute) { throw new Error(step.reason); }
    return { timeoutMs: Math.min(step.cap * minute, remainingMs - step.reserve * minute), remainingMs };
  };
}

const aggregate = "Insufficient aggregate job time remains ", insufficient = "Insufficient job time remains for ",
  preparation = aggregate + "for Windows Core archive preparation", core = jobBudget("Windows Core", {
    fetch: { cap: 20, reserve: 16, min: 17, reason: aggregate + "before fetching Windows Core inputs" },
    listing: { cap: 2, reserve: 14, min: 15, reason: preparation },
    extract: { cap: 2, reserve: 12, min: 13, reason: preparation },
    build: { cap: 40, reserve: 7, min: 13, reason: aggregate + "before the Windows Core producer build" },
    package: { cap: 7, reserve: 0, min: 7, reason: aggregate + "for the Windows Core handoff" },
  }), windowsGpuDeadlineBudget = jobBudget("Windows GPU profile", {
    build: { cap: 45, reserve: 7, min: 13, reason: aggregate + "before the Windows GPU producer" },
    package: { cap: 7, reserve: 0, min: 1, reason: aggregate + "for the Windows GPU handoff" },
  }, undefined, "Windows GPU profile"), windowsHostSdkDeadlineBudget = jobBudget("Windows host-SDK", {
    fetch: { cap: 20, reserve: 16, min: 17, reason: insufficient + "Windows host-SDK acquisition" },
    compose: { cap: 45, reserve: 4, min: 16, reason: insufficient + "offline Windows host-SDK composition" },
    package: { cap: 4, reserve: 0, min: 1, reason: insufficient + "the Windows host-SDK receipt handoff" },
  }, "Windows host-SDK CI needs a");

/** Core splits its final seven minutes between tar creation and listing.
 * @param {string} epoch @param {string} phase @param {number} [now] */
function windowsNativeCoreDeadlineBudget(epoch, phase, now) {
  const budget = core(epoch, phase, now), pack = phase === "package";
  return { ...budget, createTimeoutMs: pack ? 5 * minute : 0, listingTimeoutMs: pack ? 2 * minute : 0 };
}

/** Only hashes and counts cross the producer's workflow output channel.
 * @param {NodeJS.ProcessEnv} env @param {Record<string,string|number>} values */
function publishHashes(env, values) {
  const entries = Object.entries(values).map(([ key, value ]) => [ key, String(value) ]);
  if (Object.values(values).some(value => !isSha256(value) && !/^\d+$/.test(String(value)))) {
    throw new Error("Invalid Windows producer digest or count");
  }
  appendWorkflowOutputs(env, Object.fromEntries(entries));
}

/** Only the environment keys declared by the job can supply external transfer pins. @template {string} K
 * @param {NodeJS.ProcessEnv} env @param {Record<K,string>} names @param {string} [prefix] @param {string} [error] */
function externalPins(env, names, prefix = "", error = "") {
  const pins = /** @type {Record<K,string>} */ ({});
  for (const key of /** @type {K[]} */ (Object.keys(names))) {
    const name = names[key], value = env[prefix ? prefix + name + "_SHA256" : name];
    if (!isSha256(value)) { throw new Error(error || "Missing or malformed " + key + " pin"); }
    pins[key] = value;
  }
  return pins;
}

/** Bind SDK metadata to the just-finished producer, not a new self-attested hash.
 * @param {string} root
 * @param {{sdk_receipt_sha256:string,descriptor_sha256:string,files_provenance_sha256:string}} producer */
function windowsGpuHostSdkPins(root, producer) {
  const resultFile = path.join(root, "result.json"), { value: result } = readBuildJsonSnapshot(resultFile, undefined,
    { sha256: producer.sdk_receipt_sha256, message: "Windows GPU SDK receipt changed after its producer" });
  if (result.descriptor?.sha256 !== producer.descriptor_sha256 || !isSha256(result.overlay?.sha256) ||
      result.provenance?.sha256 !== producer.files_provenance_sha256) {
    throw new Error("Windows GPU SDK metadata differs from its producer pins");
  }
  return { resultSha256: producer.sdk_receipt_sha256, descriptorSha256: producer.descriptor_sha256,
    filesSha256: producer.files_provenance_sha256, overlaySha256: result.overlay.sha256 };
}

/** A same-run DPC++ producer must have consumed this exact source artifact, not another tar.
 * @param {string} file @param {string} manifestSha256 @param {string} sourceSha256 */
function windowsGpuDpcppManifest(file, manifestSha256, sourceSha256) {
  if (![ manifestSha256, sourceSha256 ].every(isSha256)) {
    throw new Error("DPC++ input manifest differs from its external pin");
  }
  const { value: manifest } = readBuildJsonSnapshot(file, undefined,
    { sha256: manifestSha256, message: "DPC++ input manifest differs from its external pin" });
  if (manifest.source?.tarSha256 !== sourceSha256) {
    throw new Error("DPC++ inputs consumed a different source artifact");
  }
  return manifest;
}

/** Project only Windows source roots from the admitted compiler cohort, before either producer starts.
 * @param {{rootsFile:string,source:string,prepared:string}} source @param {string} file */
function windowsSourceRoots(source, file) {
  const roots = readBuildJson(source.rootsFile), names = Object.keys(sdkComponents("windows")),
    output = path.join(source.prepared, "windows");
  if (!hasExactBuildFields(roots, Object.keys(sdkComponents("compiler"))) || fs.existsSync(output) ||
      names.some(name => roots[name] !== path.join(source.source, "roots", name))) {
    throw new Error("Pinned Windows source roots are incomplete or the preparation output is not fresh");
  }
  writeJsonExclusive(file, Object.fromEntries(names.map(name => [ name, roots[name] ])), 0o444);
  return output;
}

/** Both LLVM and host jobs must emit byte-identical, exclusive descriptor inputs.
 * @param {string} runnerTemp @param {string} suffix
 * @param {ReturnType<typeof import("./native-windows-recipes-llvm").llvmDescriptorInput>} input */
function stageDescriptorInput(runnerTemp, suffix, input) {
  const file = path.join(runnerTemp, "windows-llvm21-descriptor-input-" + suffix + ".json"),
    bytes = Buffer.from(JSON.stringify(input) + "\n");
  if (fs.existsSync(file) || bytes.length > (8 << 20)) {
    throw new Error("Windows LLVM descriptor recomposition input is not fresh and bounded");
  }
  fs.writeFileSync(file, bytes, { flag: "wx", mode: 0o600 });
  return { input, file, bytes };
}

module.exports = { stageDescriptorInput, externalPins, windowsHostSdkDeadlineBudget, windowsNativeCoreDeadlineBudget,
  windowsSourceRoots, windowsGpuDeadlineBudget, publishHashes, windowsGpuHostSdkPins, windowsGpuDpcppManifest };
