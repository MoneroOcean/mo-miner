"use strict";

const fs = require("node:fs"), path = require("node:path"), { TextDecoder } = require("node:util");

const { existingEntry, runProducerCli, checkBuild, hasExactBuildFields, stableBuildHash, sameBuildIdentity: sameFile, sha256Text,
  boundedInteger, isSha256, boundedArray } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;

const noticeName = "THIRD-PARTY-NOTICES.txt", receiptName = "native-notices.json", maximumBytes = 8 << 20, maximumInputs = 128;
const separator = "================================================================================\n";

/** @typedef {{component: string, path: string, sha256: string}} NoticeInput */

function canonicalPath(/** @type {string} */ value, /** @type {string} */ label) {
  ensure(typeof value === "string" && value.length <= 4096 && path.isAbsolute(value) && path.resolve(value) === value && !/[\0\r\n]/.test(value),
    label + " must be a canonical absolute path");
  const real = fs.realpathSync(value), same = process.platform === "win32" ? real.toLowerCase() === value.toLowerCase() : real === value;
  if (!same) { throw new Error(label + " must not traverse a symlink"); }
  return value;
}

/** Read bounded notice text through the stable-file checks of digestRegularInput. */
function readRegularText(/** @type {string} */ file, /** @type {number} */ maximum, /** @type {string} */ label) {
  /** @type {Buffer[]} */ const chunks = [];
  const snapshot = digestRegularInput(file, maximum, label, chunk => chunks.push(Buffer.from(chunk)));
  const body = Buffer.concat(chunks, snapshot.bytes);
  if (body.includes(0)) { throw new Error(label + " must not contain NUL bytes"); }
  let text;
  try { text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(body); } catch { throw new Error(label + " must be valid UTF-8"); }
  if (!Buffer.from(text, "utf8").equals(body)) { throw new Error(label + " must round-trip as UTF-8"); }
  return { body, stat: snapshot.stat, sha256: snapshot.sha256 };
}

/** Hash a bounded, canonical single-link regular file without buffering it. @param {string} file @param {number} maximum
 * @param {string} label @param {(chunk: Buffer) => void} [consume] @returns {{path:string,bytes:number,sha256:string,stat:import('node:fs').BigIntStats}} */
function digestRegularInput(file, maximum, label, consume) {
  canonicalPath(file, label);
  const beforePath = fs.lstatSync(file, { bigint: true });
  if (!beforePath.isFile() || beforePath.nlink !== 1n || beforePath.size < 1n || beforePath.size > BigInt(maximum)) {
    throw new Error(label + " must be a bounded, singly-linked regular file");
  }
  const sha256 = stableBuildHash(file, beforePath, label + " changed while hashing", { label, consume });
  canonicalPath(file, label);
  return { path: file, bytes: Number(beforePath.size), sha256, stat: beforePath };
}

/** Validate and freeze all selected source bodies before creating any output.
 * @param {unknown} value @returns {{component: string, path: string, sha256: string, bytes: number, body: Buffer, stat: import("node:fs").BigIntStats}[]} */
function noticeInputs(value) {
  ensure(boundedArray(value, 1, maximumInputs), "Notice inputs must be a nonempty bounded ordered array");
  const seen = new Set(); let total = 0;
  return value.map((row, index) => {
    ensure(hasExactBuildFields(row, [ "component", "path", "sha256" ]), "Invalid notice input row " + index);
    const input = /** @type {NoticeInput} */ (row);
    ensure(typeof input.component === "string" && Buffer.byteLength(input.component, "utf8") <= 128 &&
      /^[A-Za-z0-9][A-Za-z0-9 ._+()/-]*$/.test(input.component) && !seen.has(input.component.toLowerCase()),
    "Notice component labels must be unique bounded single-line names");
    seen.add(input.component.toLowerCase());
    if (!isSha256(input.sha256)) { throw new Error("Invalid notice input SHA-256: " + input.component); }
    const selectedPath = canonicalPath(input.path, "Notice input path"), selected = readRegularText(selectedPath, maximumBytes, "Notice input " + input.component);
    if (selected.sha256 !== input.sha256) { throw new Error("Notice input hash differs: " + input.component); }
    total += selected.body.length;
    if (total > maximumBytes) { throw new Error("Notice source bodies exceed the total size limit"); }
    return { component: input.component, path: selectedPath, sha256: selected.sha256, bytes: selected.body.length, body: selected.body, stat: selected.stat };
  });
}

/** Reopen inputs after staging or a receipt write: each must keep its file identity and SHA-256, which also
 * pins its bytes, so a replacement at either boundary fails instead of entering the notices.
 * @template {{path: string, stat: import('node:fs').BigIntStats, sha256: string}} T
 * @param {Iterable<T>} inputs @param {number} maximum @param {string} label @param {string} phase
 * @param {(input: T) => string} name */
function verifyUnchanged(inputs, maximum, label, phase, name) {
  for (const input of inputs) {
    const current = digestRegularInput(input.path, maximum, label);
    if (!sameFile(input.stat, current.stat) || current.sha256 !== input.sha256) { throw new Error(label + " changed " + phase + ": " + name(input)); }
  }
}

/** @param {ReturnType<typeof noticeInputs>} inputs @param {string} label @param {string} phase */
const verifyNoticeInputs = (inputs, label, phase) => verifyUnchanged(inputs, maximumBytes, label, phase, input => input.component);

/** Build exact source bodies under deterministic, readable component headings. @param {ReturnType<typeof noticeInputs>} inputs */
function noticeBody(inputs) {
  const chunks = [];
  for (const input of inputs) {
    chunks.push(Buffer.from(separator + "Components: " + input.component + "\n\n", "utf8"), input.body);
    if (input.body[input.body.length - 1] !== 0x0a) { chunks.push(Buffer.from("\n")); }
    chunks.push(Buffer.from("\n"));
  }
  const body = Buffer.concat(chunks);
  if (body.length > maximumBytes) { throw new Error("Assembled notice exceeds the size limit"); }
  return body;
}

function freshOutput(/** @type {string} */ output) {
  if (typeof output !== "string" || output.length > 4096 || !path.isAbsolute(output) || path.resolve(output) !== output ||
      /[\0\r\n]/.test(output)) { throw new Error("Notice output must be a fresh absolute directory"); }
  canonicalPath(path.dirname(output), "Notice output parent");
  ensure(!existingEntry(output), "Notice output must be a fresh absolute directory");
}

function writeData(/** @type {string} */ file, /** @type {Buffer} */ body) {
  const fd = fs.openSync(file, "wx", 0o644);
  try { fs.writeFileSync(fd, body); if (process.platform !== "win32") { fs.fchmodSync(fd, 0o644); } fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
  const stat = fs.lstatSync(file, { bigint: true });
  ensure(stat.isFile() && stat.nlink === 1n && stat.size === BigInt(body.length) && (process.platform === "win32" || (stat.mode & 0o777n) === 0o644n),
    "Notice output was not written as a data-only regular file");
}

/** @param {unknown} options @returns {boolean} */
function bundleInputsOption(options) {
  if (options === undefined) { return false; }
  ensure(options && typeof options === "object" && !Array.isArray(options),
    "Native notice assembly options must contain only a boolean bundleInputs flag");
  const keys = Object.keys(options);
  if (keys.length === 0) { return false; }
  const value = /** @type {Record<string, unknown>} */ (options);
  ensure(keys.length === 1 && keys[0] === "bundleInputs" && typeof value["bundleInputs"] === "boolean",
    "Native notice assembly options must contain only a boolean bundleInputs flag");
  return value["bundleInputs"];
}

/** Paths can change when notices are bundled. Bind component order, content and byte counts. */
function noticeFingerprint(/** @type {ReturnType<typeof noticeInputs>} */ inputs) {
  return sha256Text(JSON.stringify({ version: 1,
    inputs: inputs.map(({ component, sha256, bytes }) => ({ component, sha256, bytes })) }));
}

/** Assemble reviewed license texts into a fresh data-only output directory.
 * With bundleInputs, also stage the exact literal source bytes under a flat `inputs/` directory.
 * @param {unknown} value @param {string} outputDirectory @param {unknown} [options] */
function assembleNativeNotices(value, outputDirectory, options) {
  const bundleInputs = bundleInputsOption(options), inputs = noticeInputs(value), body = noticeBody(inputs);
  freshOutput(outputDirectory);
  const output = path.join(outputDirectory, noticeName), receiptPath = path.join(outputDirectory, receiptName);
  const fingerprint = noticeFingerprint(inputs);
  fs.mkdirSync(outputDirectory, { mode: 0o700 });
  canonicalPath(outputDirectory, "Created notice output directory");
  /** @type {ReturnType<typeof noticeInputs>} */ let stagedInputs = [];
  if (bundleInputs) {
    const inputDirectory = path.join(outputDirectory, "inputs");
    fs.mkdirSync(inputDirectory, { mode: 0o700 });
    canonicalPath(inputDirectory, "Created notice input directory");
    stagedInputs = inputs.map((input, index) => {
      const name = String(index).padStart(3, "0") + "-" + input.sha256 + ".txt", file = path.join(inputDirectory, name);
      writeData(file, input.body);
      const staged = readRegularText(file, maximumBytes, "Staged notice input " + input.component);
      if (staged.sha256 !== input.sha256 || staged.body.length !== input.bytes || !staged.body.equals(input.body)) {
        throw new Error("Staged notice input bytes differ: " + input.component);
      }
      return { ...input, path: file, stat: staged.stat };
    });
  }
  const sourceRecords = (bundleInputs ? stagedInputs : inputs).map(({ component, path: inputPath, sha256, bytes }) =>
    ({ component, path: inputPath, sha256, bytes }));
  // Keep failed fresh outputs for diagnosis; a retry must use a new directory.
  writeData(output, body);
  verifyNoticeInputs(inputs, "Notice input", "during assembly");
  verifyNoticeInputs(stagedInputs, "Staged notice input", "during assembly");
  const notice = { path: output, sha256: sha256Text(body), bytes: body.length };
  const receipt = { version: 1, fingerprint, inputs: sourceRecords, notice, buildOnly: true, publicationQualified: false };
  writeData(receiptPath, Buffer.from(JSON.stringify(receipt, null, 2) + "\n", "utf8"));
  ensure(sha256Text(fs.readFileSync(output)) === notice.sha256, "Assembled notice changed after writing");
  verifyNoticeInputs(stagedInputs, "Staged notice input", "after assembly");
  return receipt;
}

/** Admit the existing assembler receipt and its source bodies using a caller-supplied receipt pin. This verifies
 * provenance bytes, not license completeness. @param {string} receiptPath @param {string} expectedSha256 */
function readNativeNoticeReceipt(receiptPath, expectedSha256) {
  ensure(isSha256(expectedSha256) && path.basename(receiptPath) === receiptName,
    "Native notice receipt needs its external SHA-256 pin and canonical filename");
  const receiptFile = readRegularText(receiptPath, 1 << 20, "Native notice receipt");
  if (receiptFile.sha256 !== expectedSha256) { throw new Error("Native notice receipt external SHA-256 differs"); }
  let value;
  try { value = JSON.parse(receiptFile.body.toString("utf8")); } catch { throw new Error("Native notice receipt is not valid JSON"); }
  ensure(value && typeof value === "object" && !Array.isArray(value) &&
    hasExactBuildFields(value, [ "buildOnly", "fingerprint", "inputs", "notice", "publicationQualified", "version" ]) &&
    value.version === 1 && value.buildOnly === true && value.publicationQualified === false &&
    isSha256(value.fingerprint) && boundedArray(value.inputs, 1, maximumInputs),
  "Native notice receipt has an invalid schema or qualification status");
  const rows = /** @type {{component: string, path: string, sha256: string, bytes: number}[]} */ (value.inputs);
  for (const row of rows) {
    ensure(hasExactBuildFields(row, [ "bytes", "component", "path", "sha256" ]) &&
      boundedInteger(row.bytes, 1, maximumBytes),
    "Native notice receipt has an invalid input row");
  }
  const inputs = noticeInputs(rows.map(({ component, path: inputPath, sha256 }) => ({ component, path: inputPath, sha256 })));
  if (inputs.some((input, index) => input.bytes !== rows[index]?.bytes)) { throw new Error("Native notice receipt input size differs"); }
  const fingerprint = noticeFingerprint(inputs);
  if (fingerprint !== value.fingerprint) { throw new Error("Native notice receipt fingerprint differs"); }
  const notice = /** @type {{path: string, sha256: string, bytes: number} | null} */ (value.notice);
  const expectedNoticePath = path.join(path.dirname(receiptPath), noticeName);
  ensure(notice && hasExactBuildFields(notice, [ "bytes", "path", "sha256" ]) &&
    notice.path === expectedNoticePath && /^[a-f0-9]{64}$/.test(notice.sha256) &&
    boundedInteger(notice.bytes, 1, maximumBytes),
  "Native notice receipt has an invalid notice binding");
  const body = noticeBody(inputs), noticeFile = readRegularText(notice.path, maximumBytes, "Assembled native notice");
  ensure(notice.bytes === body.length && notice.sha256 === sha256Text(body) &&
    noticeFile.body.length === notice.bytes && noticeFile.sha256 === notice.sha256 && noticeFile.body.equals(body),
  "Assembled native notice bytes differ from its receipt inputs");
  verifyNoticeInputs(inputs, "Native notice input", "during admission");
  const receiptAfter = readRegularText(receiptPath, 1 << 20, "Native notice receipt"), noticeAfter = readRegularText(notice.path, maximumBytes, "Assembled native notice");
  ensure(sameFile(receiptFile.stat, receiptAfter.stat) && receiptAfter.sha256 === expectedSha256 && receiptAfter.body.equals(receiptFile.body) &&
    sameFile(noticeFile.stat, noticeAfter.stat) && noticeAfter.sha256 === notice.sha256 && noticeAfter.body.equals(body),
  "Native notice receipt or body changed during admission");
  return { receiptPath, receiptSha256: expectedSha256, fingerprint,
    notice: { path: notice.path, sha256: notice.sha256, bytes: notice.bytes },
    inputs: rows.map(({ component, path: inputPath, sha256, bytes }) => ({ component, path: inputPath, sha256,
      bytes })), buildOnly: true, publicationQualified: false };
}

module.exports = { assembleNativeNotices, readNativeNoticeReceipt };
runProducerCli(require.main === module, null, ([ manifestPath, outputDirectory, ...extra ]) => {
  ensure(manifestPath && outputDirectory && !extra.length && path.isAbsolute(manifestPath),
    "Usage: prepare-native-notices.js /ordered-inputs.json /fresh-output-directory");
  const manifest = JSON.parse(readRegularText(manifestPath, 1 << 20, "Notice input manifest").body.toString("utf8"));
  if (!Array.isArray(manifest)) { throw new Error("Notice manifest must be an ordered array of {component,path,sha256} rows"); }
  const result = assembleNativeNotices(manifest, outputDirectory);
  process.stdout.write("Assembled " + result.inputs.length + " notice components at " + result.notice.path + " (build-only; not publication-qualified).\n");
});
