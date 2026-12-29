"use strict";

const fs = require("node:fs"), path = require("node:path"), { createHash } = require("node:crypto"), { spawnSync } = require("node:child_process");
const { buildScopes, commandSucceeded, checkCommand, checkBuild, hashFileRange, hasExactBuildFields, fileHash,
  boundedInteger, hasControlChar, boundedArray, isRecord } = require("./build-source-inputs");
/** @type {import("./build-source-inputs").BuildAssertion} */ const ensure = checkBuild;
const COFF_TOOL_KEYS = Object.freeze([ "llvmObjcopy", "llvmReadobj", "llvmNm" ]);
const COFF_OBJECT_LIMIT = 128, COFF_OBJECT_BYTES = 256 << 20, COFF_TOTAL_BYTES = 512 << 20;
const COFF_TOOL_BYTES = 256 << 20, COFF_LOG_BYTES = 64 << 20, COFF_TIMEOUT = 120000;
const COFF_TOTAL_SECTIONS = 100000, COFF_TOTAL_RELOCATIONS = 1000000, COFF_TOTAL_SYMBOLS = 200000;
const COFF_TOTAL_LOG_BYTES = 512 << 20, COFF_RECEIPT_BYTES = 16 << 20;
// Clang MS-ABI MD5-hashes mangled names > 4096 bytes; isolation prepends a <= 65-byte prefix.
const COFF_SYMBOL_BYTES = 4096 + 65;
/** @typedef {{logBytes: number, sections: number, relocations: number, symbols: number}} CoffBudget */

/** Keep complete command/output evidence; arguments are never evaluated as shell text.
 * @param {string} output @param {string} tool @param {string[]} args @param {string} label */
function run(output, tool, args, label) {
  fs.writeFileSync(path.join(output, label + ".command.json"), JSON.stringify({ tool, args }) + "\n", { flag: "wx" });
  const result = spawnSync(tool, args, { encoding: "utf8", env: { ...process.env, LC_ALL: "C" }, timeout: 180000, maxBuffer: 64 << 20 });
  fs.writeFileSync(path.join(output, label + ".log"), (result.stdout || "") + (result.stderr || ""), { flag: "wx" });
  if (result.error || result.signal || result.status) { throw new Error(`Compiler isolation failed: ${label}`, { cause: result.error }); }
  return result.stdout;
}

/** Compiler constructors/destructors can use local C5/D5 COMDAT signatures. Those keys must be private too: renaming
 * globals alone lets the linker discard another LLVM version's constructor while leaving its weak call unresolved (a
 * null call, not a link error). @param {string} text */
function groupSignatures(text) {
  const names = [ ...text.matchAll(/^COMDAT group section \[[^\]]+\] .* \[([^\]]+)\] contains /gm) ].map((match) => match[1] || "");
  ensure(names.length === (text.match(/^.*group section /gm) || []).length && !names.some((name) => !name || /\s/.test(name)),
    "Unsupported ELF group signature format");
  return names;
}

/** Isolate an already partially linked original compiler graph, not a second library registry. This is a Linux build
 * step, never runtime extraction. Keep the narrow C bridge unchanged; all other definitions AND COMDAT selection keys
 * belong to this compiler version only. Input is trusted build output. A fresh output directory retains complete
 * failed-job evidence. @param {string} input @param {string} output
 * @param {{prefix: string, entryPoints: readonly string[]}} options */
function isolateCompilerObject(input, output, { prefix, entryPoints }) {
  ensure(process.platform === "linux" && path.isAbsolute(input) && path.isAbsolute(output) &&
    /^[A-Za-z_][A-Za-z0-9_]{0,63}_$/.test(prefix) && entryPoints.length &&
    !entryPoints.some((name) => !/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) && new Set(entryPoints).size === entryPoints.length,
  "ELF compiler isolation needs absolute paths, a private prefix and unique C entries");
  fs.mkdirSync(output);
  ensure(/Type:\s+REL \(/.test(run(output, "readelf", [ "--file-header", input ], "header")),
    "Compiler isolation requires an ELF relocatable object");
  const symbols = run(output, "nm", [ "-P", "-g", "--defined-only", input ], "definitions");
  const definitions = symbols.trim().split("\n").filter(Boolean).map((line) => line.split(/\s+/)[0] || "");
  const keep = new Set(entryPoints);
  if (entryPoints.some((name) => !definitions.includes(name))) { throw new Error("Missing compiler C bridge definition"); }
  const groups = groupSignatures(run(output, "readelf", [ "--wide", "--section-groups", input ], "groups"));
  const renamed = [ ...new Set([ ...definitions, ...groups ]) ].filter((name) => !keep.has(name));
  ensure(renamed.length && !renamed.some((name) => !name || /\s/.test(name) || name.startsWith(prefix)),
    "Empty, malformed or already isolated compiler symbols");
  const map = path.join(output, "rename.map"), object = path.join(output, "compiler.o");
  fs.writeFileSync(map, renamed.map((name) => `${name} ${prefix}${name}`).join("\n") + "\n", { flag: "wx" });
  run(output, "objcopy", [ "--redefine-syms=" + map, input, object ], "isolate");
  const after = run(output, "nm", [ "-P", "-g", "--defined-only", object ], "isolated-definitions");
  const privateOrBridge = (/** @type {string} */ name) => keep.has(name) || name.startsWith(prefix);
  const afterGroups = groupSignatures(run(output, "readelf", [ "--wide", "--section-groups", object ], "isolated-groups"));
  const undefinedSymbols = run(output, "nm", [ "-P", "-u", object ], "undefined");
  ensure(!after.trim().split("\n").some((line) => !privateOrBridge(line.split(/\s+/)[0] || "")) &&
    afterGroups.length === groups.length && !afterGroups.some((name) => !privateOrBridge(name)) &&
    !undefinedSymbols.split("\n").some((line) => line.startsWith(prefix) || /^_Z\S*(?:4llvm|5clang)/.test(line)),
  "Compiler graph is not self-contained or fully isolated");
  const receipt = { input, object, prefix, entryPoints, definitions: definitions.length, groups: groups.length,
    renamed: renamed.length, inputSha256: fileHash(input), objectSha256: fileHash(object) };
  fs.writeFileSync(path.join(output, "result.json"), JSON.stringify(receipt, null, 2) + "\n", { flag: "wx" });
  return receipt;
}

/** @param {unknown} value @returns {value is string} */
function coffAbsolutePath(value) {
  return typeof value === "string" && value.length > 0 && value.length <= 4096 && path.isAbsolute(value) &&
    !hasControlChar(value);
}

/** @param {string} file @param {string} label @param {number} maximum @returns {fs.Stats} */
function coffRegularFile(file, label, maximum) {
  if (!coffAbsolutePath(file)) { throw new Error(label + " must be an absolute path"); }
  const stat = fs.statSync(file, { throwIfNoEntry: false });
  if (!stat?.isFile() || stat.size > maximum) { throw new Error(label + " must be a bounded regular file"); }
  return stat;
}

/** @param {unknown} value @returns {value is string} */
function coffSymbolName(value) {
  return typeof value === "string" && value.length > 0 && value.length <= COFF_SYMBOL_BYTES && !/\s/.test(value) &&
    !hasControlChar(value);
}

/** @param {string} tool @param {string[]} args @param {string} cwd @param {string} label @param {CoffBudget} budget */
function invokeCoffTool(tool, args, cwd, label, budget) {
  const result = spawnSync(tool, args, { cwd, encoding: "utf8", env: { ...process.env, LC_ALL: "C" },
    timeout: COFF_TIMEOUT, maxBuffer: COFF_LOG_BYTES });
  const stdout = typeof result.stdout === "string" ? result.stdout : "", stderr = typeof result.stderr === "string" ? result.stderr : "";
  const captured = { stdout, stderr, text: stdout + stderr };
  if (!commandSucceeded(result)) {
    const error = new Error("COFF " + label + " failed", { cause: result.error });
    Object.assign(error, { coffResult: captured }); throw error;
  }
  if (Buffer.byteLength(captured.text) > COFF_LOG_BYTES) {
    const error = new Error("COFF " + label + " output is too large");
    Object.assign(error, { coffResult: { stdout: "", stderr: "output exceeded evidence cap", text: "output exceeded evidence cap\n" }}); throw error;
  }
  budget.logBytes += Buffer.byteLength(captured.text);
  if (budget.logBytes > COFF_TOTAL_LOG_BYTES) { throw new Error("COFF aggregate diagnostic budget exceeded"); }
  return captured;
}

/** @param {string} output @param {string} label @param {string} tool @param {string[]} args @param {{text: string}} result */
function recordCoffResult(output, label, tool, args, result) {
  if (!/^[A-Za-z0-9_.-]+$/.test(label)) { throw new Error("Invalid COFF evidence label"); }
  fs.writeFileSync(path.join(output, label + ".command.json"), JSON.stringify({ tool, args }) + "\n", { flag: "wx" });
  fs.writeFileSync(path.join(output, label + ".log"), result.text, { flag: "wx" });
}

/** @param {string} output @param {string} label @param {string} tool @param {string[]} args @param {CoffBudget} budget */
function recordCoffTool(output, label, tool, args, budget) {
  try {
    const result = invokeCoffTool(tool, args, output, label, budget); recordCoffResult(output, label, tool, args, result); return result;
  } catch (error) {
    const failed = /** @type {{coffResult?: {text: string}}} */ (error);
    if (failed.coffResult) { recordCoffResult(output, label, tool, args, failed.coffResult); }
    throw error;
  }
}

function coffToolRecord(/** @type {string} */ tool, /** @type {string} */ label, /** @type {CoffBudget} */ budget) {
  const bytes = coffRegularFile(tool, label, COFF_TOOL_BYTES).size, sha256 = fileHash(tool), realpath = fs.realpathSync(tool);
  const version = invokeCoffTool(tool, [ "--version" ], path.dirname(tool), label + " version", budget);
  verifyCoffStable(tool, bytes, sha256, "COFF tool");
  if (fs.realpathSync(tool) !== realpath) { throw new Error("COFF tool identity changed during admission"); }
  if (!/\bLLVM\b/i.test(version.text)) { throw new Error(label + " is not an LLVM tool"); }
  const trimmed = version.text.trim();
  return { path: tool, bytes, realpath, sha256, version: trimmed.slice(0, 4096),
    versionSha256: createHash("sha256").update(trimmed).digest("hex") };
}

/** @param {string} text @param {string} label @returns {string[]} */
function coffNmNames(text, label) {
  const names = [];
  for (const line of text.replace(/\r\n?/g, "\n").split("\n")) {
    if (!line.trim()) { continue; }
    const fields = line.trim().split(/\s+/), name = fields[0] || "";
    if (!coffSymbolName(name) || fields.length < 2) { throw new Error("Malformed COFF " + label + " output"); }
    names.push(name);
  }
  if (new Set(names).size !== names.length) { throw new Error("Duplicate COFF " + label + " symbol"); }
  return names;
}

/** @param {string} text @param {string} label */
function parseCoffInspection(text, label) {
  const normalized = text.replace(/\r\n?/g, "\n");
  if (!/^Format:\s+COFF-x86-64\s*$/m.test(normalized) || !/^Arch:\s+x86_64\s*$/m.test(normalized) ||
      !/^AddressSize:\s+64bit\s*$/m.test(normalized)) { throw new Error("Unsupported or unknown COFF format in " + label); }
  const sectionCountMatch = normalized.match(/^\s+SectionCount:\s+(\d+)\s*$/m), sectionStart = normalized.indexOf("\nSections [");
  if (!sectionCountMatch || sectionStart < 0) { throw new Error("Unresolved COFF section format in " + label); }
  const sectionBodyMatch = normalized.slice(sectionStart).match(/^\nSections \[\n([\s\S]*?)\n\]\n(?:Relocations \[|Symbols \[)/);
  ensure(sectionBodyMatch && sectionBodyMatch[1] !== undefined, "Unresolved COFF sections in " + label);
  const sections = [], sectionBlocks = [];
  for (const match of sectionBodyMatch[1].matchAll(/(?:^|\n)\x20{2}Section \{\n([\s\S]*?)\n\x20{2}\}/g)) {
    const block = match[1] || "", number = Number(block.match(/^\s*Number:\s+(\d+)\s*$/m)?.[1]),
      rawText = block.match(/^\s*RawDataSize:\s+(\S+)\s*$/m)?.[1], relocationText = block.match(/^\s*RelocationCount:\s+(\d+)\s*$/m)?.[1],
      rawName = block.match(/^\s*Name:\s*(.*?)\s*$/m)?.[1], name = rawName?.replace(/\s+\([0-9A-Fa-f ]+\)$/, "").trim() || "";
    const rawDataSize = rawText === undefined ? NaN : Number(rawText), relocationCount = relocationText === undefined ? NaN : Number(relocationText);
    const chars = [ ...block.matchAll(/\b(IMAGE_SCN_[A-Z0-9_]+)/g) ].map(item => item[1] || "");
    if (!Number.isSafeInteger(number) || number < 1 || !name || !Number.isSafeInteger(rawDataSize) || rawDataSize < 0 ||
        !Number.isSafeInteger(relocationCount) || relocationCount < 0 || !chars.length) { throw new Error("Malformed COFF section in " + label); }
    sections.push({ number, name, rawDataSize, relocationCount, chars }); sectionBlocks.push({ number, block });
  }
  ensure(sections.length === Number(sectionCountMatch[1]) && new Set(sections.map(section => section.number)).size === sections.length &&
    !sections.some((section, index) => section.number !== index + 1),
  "COFF section count or numbering is unresolved in " + label);
  const relocations = [];
  for (const { number: section, block } of sectionBlocks) {
    const body = block.match(/\n\x20{4}Relocations \[\n([\s\S]*?)\n\x20{4}\]/)?.[1] || "";
    for (const line of body.split("\n")) {
      if (!line.trim()) { continue; }
      const item = line.match(/^\s*(0x[0-9A-Fa-f]+)\s+(\S+)\s+(.+?)(?:\s+\(\d+\))?\s*$/);
      if (!item || !item[1] || !item[2] || !item[3]) { throw new Error("Malformed COFF relocation in " + label); }
      relocations.push({ section, offset: item[1], type: item[2], symbol: item[3].trim() });
    }
  }
  const symbolStart = normalized.indexOf("\nSymbols [");
  if (symbolStart < 0) { throw new Error("Unresolved COFF symbol format in " + label); }
  for (const section of sections) {
    ensure(section.relocationCount === relocations.filter(relocation => relocation.section === section.number).length,
      "COFF relocation count is unresolved in " + label);
  }
  const symbolBody = normalized.slice(symbolStart), symbols = [ ...symbolBody.matchAll(/(?:^|\n)\x20{2}Symbol \{\n([\s\S]*?)\n\x20{2}\}/g) ];
  if (!symbols.length) { throw new Error("Unresolved COFF symbol format in " + label); }
  const selections = [];
  for (const match of symbols) {
    const block = match[1] || "", aux = block.match(/\n\x20{4}AuxSectionDef \{\n([\s\S]*?)\n\x20{4}\}/), auxBlock = aux?.[1] || "";
    const selectionLine = auxBlock.match(/^\s*Selection:\s*(?:(?:[A-Za-z]+)\s+)?\((0x[0-9A-Fa-f]+)\)\s*$/m) ||
      auxBlock.match(/^\s*Selection:\s*(0x[0-9A-Fa-f]+)\s*$/m);
    if (!auxBlock || !selectionLine || !selectionLine[1]) { continue; }
    const number = Number(block.match(/^\s*Section:\s*.*\((-?\d+)\)\s*$/m)?.[1]), selection = Number.parseInt(selectionLine[1], 16),
      associationText = auxBlock.match(/^\s*AssocSection:\s*.*\((-?\d+)\)\s*$/m)?.[1], association = associationText === undefined ? undefined : Number(associationText);
    ensure(Number.isSafeInteger(number) && number >= 1 && boundedInteger(selection, 0, 7) &&
      (selection !== 5 || (association !== undefined && Number.isSafeInteger(association) && association >= 1)) && (selection === 5 || association === undefined),
    "Unsupported COFF COMDAT selection in " + label);
    selections.push({ number, selection, association });
  }
  if (!selections.length) { throw new Error("COFF has no section selection metadata in " + label); }
  const comdats = new Map(sections.filter(section => section.chars.includes("IMAGE_SCN_LNK_COMDAT")).map(section => [ section.number, section.name ]));
  const selected = selections.filter(item => item.selection !== 0);
  ensure(new Set(selections.map(item => item.number)).size === selections.length &&
    selected.length === comdats.size && !selected.some(item => !comdats.has(item.number)) &&
    !selected.some(item => item.selection === 5 && (!comdats.has(item.association || 0) || item.association === item.number)),
  "COFF COMDAT section keys are unresolved in " + label);
  const associativeXdata = selected.filter(item => item.selection === 5 && comdats.get(item.number) === ".xdata")
    .map(({ number, association }) => ({ number, association }));
  return { metadata: { sections, selections, associativeXdata }, relocations };
}

/** Raw LLVM reports already retain full structural evidence. Keep the manifest compact without
 * weakening any comparison; separate linker-text changes from immutable code/data metadata.
 * @param {ReturnType<typeof parseCoffInspection>["metadata"]} metadata @param {ReturnType<typeof coffPayloads>} payloads @param {number} directive */
function coffEvidenceDigests(metadata, payloads, directive) {
  const digest = (/** @type {unknown} */ value) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  return { metadataSha256: digest(metadata), payloadSha256: digest(payloads),
    nonDirectiveMetadataSha256: digest({ ...metadata, sections: metadata.sections.filter(section => section.number !== directive) }),
    nonDirectivePayloadSha256: digest(payloads.filter(section => section.number !== directive)) };
}

/** @param {Array<{section: number, offset: string, type: string, symbol: string}>} relocations @param {Set<string>} definitions @param {Set<string>} publicNames @param {string} prefix */
function coffRelocationDigest(relocations, definitions, publicNames, prefix) {
  const mapped = relocations.map(relocation => ({ ...relocation, symbol: definitions.has(relocation.symbol) && !publicNames.has(relocation.symbol) ? prefix + relocation.symbol : relocation.symbol }));
  return { count: mapped.length, sha256: createHash("sha256").update(JSON.stringify(mapped)).digest("hex") };
}

/** @param {string} file @param {number} bytes @param {string} sha256 @param {string} label */
function verifyCoffStable(file, bytes, sha256, label) {
  const stat = coffRegularFile(file, label, COFF_OBJECT_BYTES);
  if (stat.size !== bytes || fileHash(file) !== sha256) { throw new Error(label + " changed during isolation"); }
}

/** Hash original section data, not file offsets or symbol-table bytes that objcopy may relocate.
 * Stream bounded COFF/bigobj payloads directly: dumping sections through objcopy can rewrite
 * its input, and metadata/relocation equality alone does not prove host code survived.
 * @param {string} file @param {(section: number, data: Buffer) => void} [visit] */
function coffPayloads(file, visit) {
  const fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK);
  try {
    const stat = fs.fstatSync(fd), header = Buffer.alloc(56), section = Buffer.alloc(40), chunk = Buffer.allocUnsafe(1 << 20);
    if (!stat.isFile() || stat.size < 20 || stat.size > COFF_OBJECT_BYTES || fs.readSync(fd, header, 0, 20, 0) !== 20) { throw new Error("Invalid bounded COFF payload input"); }
    const big = header.readUInt16LE(0) === 0 && header.readUInt16LE(2) === 0xffff;
    if (big && fs.readSync(fd, header, 20, 36, 20) !== 36) { throw new Error("Truncated COFF bigobj header"); }
    const start = big ? 56 : 20, count = big ? header.readUInt32LE(44) : header.readUInt16LE(2);
    if ((big ? header.readUInt16LE(6) !== 0x8664 || header.readUInt16LE(4) < 2 : header.readUInt16LE(0) !== 0x8664 || header.readUInt16LE(16) !== 0) ||
        !count || count > COFF_TOTAL_SECTIONS || start + count * 40 > stat.size) { throw new Error("Unsupported COFF payload header"); }
    const payloads = []; let total = 0;
    for (let index = 0; index < count; index++) {
      ensure(fs.readSync(fd, section, 0, 40, start + index * 40) === 40, "Truncated COFF section table");
      const bytes = section.readUInt32LE(16), offset = section.readUInt32LE(20), uninitialized = Boolean(section.readUInt32LE(36) & 0x80);
      total += bytes;
      if (total > COFF_OBJECT_BYTES || (bytes && (!offset ? !uninitialized : offset < start + count * 40 || offset + bytes > stat.size))) { throw new Error("Invalid bounded COFF section payload"); }
      const hash = createHash("sha256");
      // LLVM can materialize an uninitialized .bss payload as explicit zeros. Its logical
      // bytes, size and flags must match; the presence of raw storage is not semantic.
      if (!offset) { chunk.fill(0, 0, Math.min(bytes, chunk.length)); }
      for (let position = 0; position < bytes;) {
        const wanted = Math.min(chunk.length, bytes - position), read = offset ? fs.readSync(fd, chunk, 0, wanted, offset + position) : wanted;
        if (!read) { throw new Error("Truncated COFF section payload"); }
        hash.update(chunk.subarray(0, read)); visit?.(index + 1, chunk.subarray(0, read)); position += read;
      }
      payloads.push({ number: index + 1, bytes, virtualSize: section.readUInt32LE(8), characteristics: section.readUInt32LE(36), sha256: hash.digest("hex") });
    }
    return payloads;
  } finally { fs.closeSync(fd); }
}

/** Symbol references also occur as linker text, not COFF relocations. Keep CRT/library policy
 * literal and change only mapped INCLUDE/EXPORT/ALTERNATENAME names, preserving quoting.
 * @param {string} text @param {Map<string, string>} names */
function rewriteCoffDirectives(text, names) {
  /** @type {Array<[string, string]>} */ const alternates = [];
  let rewritten = 0;
  const output = text.replace(/([/-](?:include|export|alternatename):)(?:"([^"\0]*)"|([^\s"\0]+))/gi, (_whole, option, quoted, bare) => {
    const argument = quoted === undefined ? bare : quoted, kind = option.toLowerCase();
    const split = kind.endsWith("export:") ? argument.indexOf(",") : -1;
    const reference = split < 0 ? argument : argument.slice(0, split), suffix = split < 0 ? "" : argument.slice(split);
    const parts = reference.split("=");
    if (parts.some((/** @type {string} */ part) => !coffSymbolName(part)) || parts.length > 2 ||
        (kind.endsWith("alternatename:") ? parts.length !== 2 : kind.endsWith("include:") && parts.length !== 1)) { throw new Error("Unsupported COFF symbol directive"); }
    if (kind.endsWith("alternatename:")) { alternates.push([ parts[0], parts[1] ]); }
    const mapped = parts.map((/** @type {string} */ name) => { const replacement = names.get(name); if (replacement) { rewritten++; } return replacement || name; }).join("=") + suffix;
    return option + (quoted === undefined ? mapped : '"' + mapped + '"');
  });
  return { text: output, rewritten, alternates };
}

/** Read only the bounded linker-text section; hashing still streams all code/data unchanged. */
function coffDirectiveText(/** @type {string} */ file, /** @type {number} */ number) {
  /** @type {Buffer[]} */ const chunks = []; let size = 0;
  coffPayloads(file, (section, data) => {
    if (section !== number) { return; }
    if ((size += data.length) > 1 << 20) { throw new Error("COFF directives exceed the text budget"); }
    chunks.push(Buffer.from(data));
  });
  const data = Buffer.concat(chunks), text = data.toString("utf8");
  if (!Buffer.from(text).equals(data)) { throw new Error("COFF directives are not valid UTF-8"); }
  return text;
}

/** LLVM's COFF update-section cannot grow data. Append new linker text to a private copy,
 * update only its raw-data header/section length, then let objcopy rebuild the final object.
 * Original code, relocations, symbol indices and the source file remain untouched.
 * @param {string} input @param {string} output @param {number} number @param {string} text */
function stageCoffDirectives(input, output, number, text) {
  fs.copyFileSync(input, output, fs.constants.COPYFILE_EXCL);
  const fd = fs.openSync(output, "r+");
  try {
    const size = fs.fstatSync(fd).size, header = Buffer.alloc(56), data = Buffer.from(text), patch = Buffer.alloc(8);
    if (fs.readSync(fd, header, 0, 20, 0) !== 20) { throw new Error("Truncated COFF directive staging header"); }
    const big = header.readUInt16LE(0) === 0 && header.readUInt16LE(2) === 0xffff;
    if (big && fs.readSync(fd, header, 20, 36, 20) !== 36) { throw new Error("Truncated bigobj directive staging header"); }
    const start = big ? 56 : 20, count = big ? header.readUInt32LE(44) : header.readUInt16LE(2), offset = Math.ceil(size / 4) * 4;
    if (number < 1 || number > count || offset + data.length > COFF_OBJECT_BYTES) { throw new Error("COFF directive staging exceeds bounds"); }
    fs.writeSync(fd, data, 0, data.length, offset);
    patch.writeUInt32LE(data.length, 0); patch.writeUInt32LE(offset, 4);
    fs.writeSync(fd, patch, 0, 8, start + (number - 1) * 40 + 16);
    // The section-definition auxiliary symbol repeats the raw-data length. Keep that
    // metadata consistent as well; ordinary symbols and COMDAT selection never change.
    const symbols = header.readUInt32LE(big ? 48 : 8), symbolCount = header.readUInt32LE(big ? 52 : 12), symbolBytes = big ? 20 : 18;
    if (symbols + symbolCount * symbolBytes > size) { throw new Error("Invalid staged COFF symbol table"); }
    const symbol = Buffer.alloc(symbolBytes);
    for (let index = 0; index < symbolCount;) {
      if (fs.readSync(fd, symbol, 0, symbolBytes, symbols + index * symbolBytes) !== symbolBytes) { throw new Error("Truncated staged COFF symbol"); }
      const auxiliaries = symbol[symbolBytes - 1] || 0, section = big ? symbol.readInt32LE(12) : symbol.readInt16LE(12);
      if (index + auxiliaries >= symbolCount) { throw new Error("Invalid staged COFF auxiliary count"); }
      if (section === number && symbol[symbolBytes - 2] === 3 && auxiliaries === 1 && symbol.toString("ascii", 0, 8) === ".drectve") {
        fs.writeSync(fd, patch, 0, 4, symbols + (index + 1) * symbolBytes);
      }
      index += 1 + auxiliaries;
    }
  } finally { fs.closeSync(fd); }
}

/** @param {unknown} value @returns {{tools: {llvmObjcopy: string, llvmReadobj: string, llvmNm: string}, objects: string[], output: string, prefix: string, entryPoints: string[]}} */
function validateCoffOptions(value) {
  if (!isRecord(value)) { throw new Error("COFF isolation needs an explicit options object"); }
  const options = /** @type {{tools: unknown, objects: unknown, output: unknown, prefix: unknown, entryPoints: unknown}} */ (value), keys = Object.keys(options).sort();
  if (keys.join(",") !== "entryPoints,objects,output,prefix,tools") { throw new Error("COFF isolation options are incomplete or contain unsupported fields"); }
  const output = /** @type {string} */ (options.output);
  ensure(coffAbsolutePath(output) && !fs.existsSync(output) && fs.statSync(path.dirname(output), { throwIfNoEntry: false })?.isDirectory(),
    "COFF isolation output must be a new absolute directory in an existing directory");
  const rawObjects = options.objects;
  if (!boundedArray(rawObjects, 1, COFF_OBJECT_LIMIT) ||
      rawObjects.some(file => !coffAbsolutePath(file))) { throw new Error("COFF isolation objects must be bounded absolute paths"); }
  const objects = /** @type {string[]} */ (rawObjects);
  const seen = new Set(); let total = 0;
  for (const [ index, file ] of objects.entries()) {
    const stat = coffRegularFile(file, "COFF object " + index, COFF_OBJECT_BYTES), real = fs.realpathSync(file);
    if (seen.has(real)) { throw new Error("COFF isolation objects must be distinct"); }
    seen.add(real); total += stat.size;
  }
  if (total > COFF_TOTAL_BYTES) { throw new Error("COFF isolation inputs exceed the bounded total size"); }
  const prefix = /** @type {string} */ (options.prefix);
  ensure(typeof options.prefix === "string" && /^[A-Za-z_][A-Za-z0-9_]{0,63}_$/.test(prefix),
    "COFF isolation needs a private symbol prefix");
  const rawEntryPoints = options.entryPoints;
  ensure(Array.isArray(rawEntryPoints) && rawEntryPoints.length && rawEntryPoints.length <= 1024 &&
    !rawEntryPoints.some(name => typeof name !== "string" || !/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) &&
    new Set(rawEntryPoints).size === rawEntryPoints.length && !rawEntryPoints.some(name => name.startsWith(prefix)),
  "COFF isolation needs unique public C factory names");
  const valueTools = options.tools;
  if (!hasExactBuildFields(valueTools, COFF_TOOL_KEYS) ||
      COFF_TOOL_KEYS.some(name => !coffAbsolutePath(/** @type {Record<string, unknown>} */ (valueTools)[name]))) {
    throw new Error("COFF isolation needs three absolute LLVM tools");
  }
  const tools = /** @type {{llvmObjcopy: string, llvmReadobj: string, llvmNm: string}} */ (valueTools);
  return { tools, objects, output, prefix, entryPoints: /** @type {string[]} */ (rawEntryPoints) };
}

/** An unresolved alternate is external ABI glue, not a private definition. Preserve its
 * fallback chain so the CRT can still supply a strong override. Shared by object and archive
 * isolation; renaming either end independently can disable overrides or create link conflicts.
 * @param {Set<string>} definitions @param {Array<[string, string]>} alternatives @param {number} [maximum] */
function coffExternalFallbacks(definitions, alternatives, maximum = COFF_TOTAL_SYMBOLS) {
  const aliases = new Map(), shared = new Set();
  if (!boundedInteger(maximum, 0, COFF_TOTAL_SYMBOLS)) { throw new Error("Invalid COFF fallback budget"); }
  for (const [ name, fallback ] of alternatives) {
    if (aliases.has(name) && aliases.get(name) !== fallback) { throw new Error("Conflicting COFF fallback aliases"); }
    aliases.set(name, fallback);
    if (aliases.size > maximum) { throw new Error("COFF aggregate metadata budget exceeded"); }
  }
  const pending = [ ...aliases.keys() ].filter(name => !definitions.has(name));
  for (let name; (name = pending.pop()) !== undefined;) {
    if (shared.has(name)) { continue; }
    shared.add(name);
    const fallback = !definitions.has(name) && aliases.get(name);
    if (fallback) { pending.push(fallback); }
  }
  return shared;
}

/** Isolate a complete set of trusted Windows x64 COFF objects with one map. LLVM's COFF
 * inspection is the format boundary: section selection and associated unwind sections are
 * compared before/after, while only complete external definitions and their relocations are
 * renamed. The producer supplies the graph closure; unresolved SDK/runtime imports remain
 * unchanged. No ELF partial link or runtime library loading is involved.
 * @param {{tools: {llvmObjcopy: string, llvmReadobj: string, llvmNm: string}, objects: string[], output: string, prefix: string, entryPoints: string[]}} options */
function isolateCoffObjects(options) {
  const selected = validateCoffOptions(options), budget = { logBytes: 0, sections: 0, relocations: 0, symbols: 0 }, toolRecords = {
    llvmObjcopy: coffToolRecord(selected.tools.llvmObjcopy, "llvm-objcopy", budget),
    llvmReadobj: coffToolRecord(selected.tools.llvmReadobj, "llvm-readobj", budget),
    llvmNm: coffToolRecord(selected.tools.llvmNm, "llvm-nm", budget)
  };
  /** @param {string} object @param {string} labelPrefix @param {(name: string, tool: string, args: string[]) => string} read */
  function inspect(object, labelPrefix, read) {
    const report = read("readobj", selected.tools.llvmReadobj, [ "--file-headers", "--sections", "--section-relocations", "--symbols", object ]);
    const inspection = parseCoffInspection(report, object);
    const definitions = read("definitions", selected.tools.llvmNm, [ "-P", "-g", "--defined-only", object ]);
    const imports = read("undefined", selected.tools.llvmNm, [ "-P", "--undefined-only", object ]);
    return { ...inspection, definitions: coffNmNames(definitions, labelPrefix + "definitions"), undefinedSymbols: coffNmNames(imports, labelPrefix + "undefined") };
  }
  const records = selected.objects.map((object, index) => {
    const stat = coffRegularFile(object, "COFF input " + index, COFF_OBJECT_BYTES), sha256 = fileHash(object);
    /** @type {Array<{label: string, tool: string, args: string[], result: {text: string}}>} */ const evidence = [];
    const { metadata, relocations, definitions, undefinedSymbols } = inspect(object, "", (name, tool, args) => {
      const result = invokeCoffTool(tool, args, path.dirname(object), "COFF input " + index + " " + name, budget);
      evidence.push({ label: "input-" + index + "-" + name, tool, args, result: { text: result.text }});
      return result.stdout;
    });
    budget.sections += metadata.sections.length; budget.relocations += relocations.length; budget.symbols += definitions.length + undefinedSymbols.length;
    if (budget.sections > COFF_TOTAL_SECTIONS || budget.relocations > COFF_TOTAL_RELOCATIONS || budget.symbols > COFF_TOTAL_SYMBOLS) { throw new Error("COFF aggregate metadata budget exceeded"); }
    const sections = metadata.sections.filter(section => section.name === ".drectve");
    if (sections.length > 1 || sections.some(section => section.relocationCount)) { throw new Error("Unsupported COFF directive section"); }
    const number = sections[0]?.number || 0, original = number ? coffDirectiveText(object, number) : "";
    return { path: object, bytes: stat.size, sha256, payloads: coffPayloads(object), metadata, relocations, definitions, undefinedSymbols, evidence,
      relocationDigest: { count: 0, sha256: "" }, directives: { number, original, ...rewriteCoffDirectives(original, new Map()) }};
  });
  const allDefinitions = new Set(records.flatMap(record => record.definitions)), entrySet = new Set(selected.entryPoints), publicCounts = new Map();
  for (const record of records) {
    for (const name of record.definitions) { publicCounts.set(name, (publicCounts.get(name) || 0) + (entrySet.has(name) ? 1 : 0)); }
  }
  if (selected.entryPoints.some(name => !allDefinitions.has(name) || publicCounts.get(name) !== 1)) { throw new Error("COFF public factory definitions are missing or duplicated"); }
  const sharedFallbackSymbols = coffExternalFallbacks(allDefinitions, records.flatMap(record => record.directives.alternates), COFF_TOTAL_SYMBOLS - budget.symbols);
  for (const name of sharedFallbackSymbols) { entrySet.add(name); }
  const undefinedImports = new Set(records.flatMap(record => record.undefinedSymbols));
  const privateDefinitions = [ ...allDefinitions ].filter(name => !entrySet.has(name)).sort();
  if (!privateDefinitions.length || privateDefinitions.some(name => name.startsWith(selected.prefix))) { throw new Error("COFF graph has no fresh private definitions or is already isolated"); }
  const mapEntries = privateDefinitions.map(name => ({ from: name, to: selected.prefix + name }));
  const directiveNames = new Map(mapEntries.map(entry => [ entry.from, entry.to ]));
  const mappedNames = new Set(mapEntries.map(entry => entry.to));
  ensure(mappedNames.size === mapEntries.length && ![ ...mappedNames ].some(name => !coffSymbolName(name) || allDefinitions.has(name) || undefinedImports.has(name)) &&
    !records.some(record => record.undefinedSymbols.some(name => name.startsWith(selected.prefix))),
  "COFF private symbol mapping collides with an existing definition or import");
  for (const record of records) {
    Object.assign(record.directives, rewriteCoffDirectives(record.directives.original, directiveNames));
    record.relocationDigest = coffRelocationDigest(record.relocations, allDefinitions, entrySet, selected.prefix);
    record.relocations = [];
  }
  for (const record of records) { verifyCoffStable(record.path, record.bytes, record.sha256, "COFF input"); }
  const mapPath = path.join(selected.output, "rename.map");
  // All semantic checks above run before creating the output directory. A malformed object,
  // unsupported format, or bad trust boundary therefore cannot create a partial receipt.
  fs.mkdirSync(selected.output);
  for (const record of records) {
    verifyCoffStable(record.path, record.bytes, record.sha256, "COFF input");
    // Capture the original bounded inspection, not a second execution. Rehashing proves these
    // are still the same object bytes; duplicate LLVM dumps waste both the log cap and disk.
    for (const evidence of record.evidence) { recordCoffResult(selected.output, evidence.label, evidence.tool, evidence.args, evidence.result); }
    record.evidence = [];
  }
  const mapText = mapEntries.map(entry => entry.from + " " + entry.to).join("\n") + "\n";
  fs.writeFileSync(mapPath, mapText, { flag: "wx" });
  const outputs = [];
  for (const [ index, record ] of records.entries()) {
    verifyCoffStable(record.path, record.bytes, record.sha256, "COFF input");
    const outputObject = path.join(selected.output, "object-" + String(index).padStart(4, "0") + ".obj"),
      isolateArgs = [ "--redefine-syms=" + mapPath, record.path, outputObject ];
    if (record.directives.rewritten) {
      const file = path.join(selected.output, "directives-" + index + ".txt");
      fs.writeFileSync(file, record.directives.text, { flag: "wx" });
      const staged = path.join(selected.output, "directives-" + index + ".obj");
      stageCoffDirectives(record.path, staged, record.directives.number, record.directives.text);
      isolateArgs[1] = staged;
    }
    recordCoffTool(selected.output, "isolate-" + index, selected.tools.llvmObjcopy, isolateArgs, budget);
    if (fs.lstatSync(outputObject).isSymbolicLink()) { throw new Error("COFF isolated output must not be a symlink"); }
    coffRegularFile(outputObject, "COFF isolated object " + index, COFF_OBJECT_BYTES);
    const { metadata, relocations, definitions, undefinedSymbols } = inspect(outputObject, "output ", (name, tool, args) =>
      recordCoffTool(selected.output, "output-" + index + "-" + name, tool, args, budget).stdout);
    const expectedDefinitions = record.definitions.map(name => entrySet.has(name) ? name : selected.prefix + name).sort(), expectedUndefined = record.undefinedSymbols.map(name => allDefinitions.has(name) && !entrySet.has(name) ? selected.prefix + name : name).sort(),
      actualDefinitions = definitions.slice().sort(), actualUndefined = undefinedSymbols.slice().sort(), relocationDigest = coffRelocationDigest(relocations, allDefinitions, entrySet, selected.prefix);
    const expectedMetadata = { ...record.metadata, sections: record.metadata.sections.map(section => section.number === record.directives.number && record.directives.rewritten
      ? { ...section, rawDataSize: Buffer.byteLength(record.directives.text) } : section) };
    ensure(JSON.stringify(actualDefinitions) === JSON.stringify(expectedDefinitions) && JSON.stringify(actualUndefined) === JSON.stringify(expectedUndefined) &&
      JSON.stringify(metadata) === JSON.stringify(expectedMetadata) && relocationDigest.count === record.relocationDigest.count && relocationDigest.sha256 === record.relocationDigest.sha256,
    "COFF graph isolation changed definitions, imports, relocations or section metadata");
    if (actualDefinitions.some(name => privateDefinitions.includes(name)) || actualUndefined.some(name => privateDefinitions.includes(name)) ||
        relocations.some(relocation => privateDefinitions.includes(relocation.symbol))) { throw new Error("COFF graph retains an old private collision definition or reference"); }
    const payloads = coffPayloads(outputObject);
    const expectedPayloads = record.payloads.map(section => section.number === record.directives.number && record.directives.rewritten
      ? { ...section, bytes: Buffer.byteLength(record.directives.text), sha256: createHash("sha256").update(record.directives.text).digest("hex") } : section);
    if (JSON.stringify(payloads) !== JSON.stringify(expectedPayloads)) { throw new Error("COFF graph isolation changed section payload bytes"); }
    outputs.push({ path: outputObject, bytes: fs.statSync(outputObject).size, sha256: fileHash(outputObject), definitions: definitions.length,
      undefined: undefinedSymbols.length, sections: metadata.sections.length,
      ...coffEvidenceDigests(metadata, payloads, record.directives.number),
      directives: { rewritten: record.directives.rewritten, inputSha256: createHash("sha256").update(record.directives.original).digest("hex"), outputSha256: createHash("sha256").update(record.directives.text).digest("hex") }});
  }
  for (const record of records) { verifyCoffStable(record.path, record.bytes, record.sha256, "COFF input"); }
  for (const tool of Object.values(toolRecords)) {
    verifyCoffStable(tool.path, tool.bytes, tool.sha256, "COFF tool");
    ensure(fs.realpathSync(tool.path) === tool.realpath, "COFF tool identity changed during isolation");
  }
  for (const output of outputs) { verifyCoffStable(output.path, output.bytes, output.sha256, "COFF isolated output"); }
  const directivesUnchanged = records.every(record => !record.directives.rewritten);
  const receipt = { version: 1, kind: "windows-coff-graph-isolation", scope: "Provided COFF private definitions isolated; public C factories and external ABI fallback bindings preserved; SDK host/runtime and SYCL images remain outside this operation",
    output: selected.output, prefix: selected.prefix, entryPoints: selected.entryPoints, tools: toolRecords, budget,
    sharedFallbackSymbols: [ ...sharedFallbackSymbols ].sort(),
    inputs: records.map(record => ({ path: record.path, bytes: record.bytes, sha256: record.sha256, definitions: record.definitions.length,
      undefined: record.undefinedSymbols.length, sections: record.metadata.sections.length, comdat: record.metadata.selections.filter(item => item.selection !== 0).length,
      associativeXdata: record.metadata.associativeXdata.length, ...coffEvidenceDigests(record.metadata, record.payloads, record.directives.number) })),
    map: { path: mapPath, sha256: fileHash(mapPath), entries: mapEntries }, outputs,
    checks: { sectionMetadataPreserved: directivesUnchanged, sectionPayloadsPreserved: directivesUnchanged,
      nonDirectiveMetadataPreserved: true, nonDirectivePayloadsPreserved: true, linkerDirectiveReferencesPreserved: true, externalFallbackAliasesPreserved: true,
      comdatSelectionPreserved: true, associativeXdataPreserved: true,
      oldCollisionDefinitions: 0, oldCollisionReferences: 0, privateUndefinedReferencesRenamed: true, externalUndefinedImportsPreserved: true }};
  const receiptText = JSON.stringify(receipt, null, 2) + "\n";
  ensure(Buffer.byteLength(receiptText) <= COFF_RECEIPT_BYTES, "COFF aggregate receipt budget exceeded");
  fs.writeFileSync(path.join(selected.output, "result.json"), receiptText, { flag: "wx" });
  return receipt;
}

const archiveBytes = 256 << 20, memberBytes = 64 << 20, diagnosticBytes = 256 << 20;

/** Read a bounded archive/object region exactly; never trust member lengths as allocations. */
function read(/** @type {number} */ fd, /** @type {number} */ offset, /** @type {number} */ size) {
  if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(size) || offset < 0 || size < 0 || size > memberBytes || offset + size > fs.fstatSync(fd).size) {
    throw new Error("COFF archive read exceeds bounds");
  }
  const data = Buffer.alloc(size);
  for (let done = 0; done < size;) {
    const bytes = fs.readSync(fd, data, done, size - done, offset + done);
    if (!bytes) { throw new Error("Truncated COFF archive"); } done += bytes;
  }
  return data;
}

/** Enumerate bounded regular ar containers without trusting their index or extracting paths. @param {number} fd */
function* rawMembers(fd) {
  const stat = fs.fstatSync(fd), size = stat.size;
  if (!stat.isFile() || size > archiveBytes || read(fd, 0, 8).toString() !== "!<arch>\n") { throw new Error("Expected a bounded regular COFF archive"); }
  for (let offset = 8; offset < size;) {
    const header = read(fd, offset, 60), token = header.toString("ascii", 0, 16).trim(), text = header.toString("ascii", 48, 58).trim();
    const bytes = Number(text), start = offset + 60;
    if (!/^\d+$/.test(text) || header.toString("ascii", 58) !== "`\n" || !Number.isSafeInteger(bytes) || bytes > memberBytes || start + bytes + bytes % 2 > size) {
      throw new Error("Malformed COFF archive member boundary");
    }
    yield { token, offset: start, bytes }; offset = start + bytes + bytes % 2;
  }
}

/** Resolve member names only as evidence. Thin/BSD formats remain unsupported. @param {number} fd */
function* members(fd) {
  let names = Buffer.alloc(0), count = 0;
  for (const { token, offset: start, bytes } of rawMembers(fd)) {
    if (token === "//") { names = read(fd, start, bytes); } else if (![ "/", "/SYM64/" ].includes(token)) {
      let name = token.replace(/\/$/, "");
      if (/^\/\d+$/.test(token)) {
        const index = Number(token.slice(1)); let end = index;
        checkBuild(Number.isSafeInteger(index) && index < names.length, "Invalid COFF archive long name");
        while (end < names.length && names[end] !== 0 && names[end] !== 10) { end++; }
        if (end === names.length) { throw new Error("Unterminated COFF archive long name"); }
        name = names.toString("utf8", index, end).replace(/\/$/, "");
      }
      if (!name || name.length > 4096 || hasControlChar(name) || token.startsWith("#1/") || ++count > 100000) { throw new Error("Unsupported COFF archive member"); }
      yield { name, offset: start, bytes };
    }
  }
  if (!count) { throw new Error("COFF archive contains no objects"); }
}

/** Hash one bounded file region without retaining the region in memory.
 * @param {number} fd @param {number} offset @param {number} bytes @param {Buffer} buffer */
function hashRegion(fd, offset, bytes, buffer) {
  if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(bytes) || offset < 0 || bytes < 0 || offset + bytes > fs.fstatSync(fd).size) {
    throw new Error("COFF archive hash exceeds bounds");
  }
  return hashFileRange(fd, offset, bytes, buffer, "Truncated COFF archive hash input");
}

/** Reject aliases and symlinked inputs, then compare the opened regular file with its path. */
function canonicalInput(/** @type {string} */ file, /** @type {"file" | "directory"} */ kind) {
  if (typeof file !== "string" || !file || file.length > 4096 || !path.isAbsolute(file) || hasControlChar(file)) { throw new Error("COFF archive inputs must be canonical absolute paths"); }
  const resolved = path.resolve(file), real = fs.realpathSync(file), lstat = fs.lstatSync(file);
  const samePath = process.platform === "win32" ? resolved.toLowerCase() === real.toLowerCase() : resolved === real;
  const validType = kind === "file" ? lstat.isFile() : lstat.isDirectory();
  checkBuild(samePath && validType, "COFF archive input is not a canonical regular " + kind + ": " + file);
  return real;
}

/** Freeze regular-file identity and timestamps around a read-only audit. */
function sameFileState(/** @type {fs.BigIntStats} */ before, /** @type {fs.BigIntStats} */ after) {
  return before.dev === after.dev && before.ino === after.ino && before.size === after.size && before.mtimeNs === after.mtimeNs && before.ctimeNs === after.ctimeNs;
}

/** @param {string} file @param {number} fd @param {"file" | "directory"} kind */
function verifyOpenedPath(file, fd, kind) {
  const real = canonicalInput(file, kind), opened = fs.fstatSync(fd, { bigint: true }), named = fs.statSync(real, { bigint: true });
  if (!sameFileState(opened, named)) { throw new Error("COFF archive input path changed during audit: " + file); }
}

/** Verify that a COFF archive is exactly the compiler's expected build-relative object set.
 * Names are evidence only: this never extracts archive members or follows their paths.
 * @param {string} archive @param {string} buildRoot @param {string[]} expectedObjects
 * @returns {{members: number, objects: Array<{path: string, sha256: string, bytes: number}>, archiveSha256: string}} */
function auditCoffArchiveInputs(archive, buildRoot, expectedObjects) {
  if (!boundedArray(expectedObjects, 1, 100000)) { throw new Error("Invalid expected COFF archive object set"); }
  const root = canonicalInput(buildRoot, "directory"), archivePath = canonicalInput(archive, "file"), expected = new Map(), buffer = Buffer.allocUnsafe(64 << 10);
  for (const name of expectedObjects) {
    if (typeof name !== "string" || !name || name.length > 4096 || /[\\:\0]/.test(name) || hasControlChar(name) ||
        path.posix.isAbsolute(name) || name.split("/").some(part => !part || part === "." || part === "..") || !/\.obj$/i.test(name) ||
        path.posix.normalize(name) !== name || expected.has(name)) { throw new Error("Invalid or duplicate expected COFF archive object path"); }
    const file = path.join(root, ...name.split("/")), resolved = canonicalInput(file, "file"), relative = path.relative(root, resolved);
    checkBuild(relative && !relative.startsWith(".." + path.sep) && !path.isAbsolute(relative) && relative.split(path.sep).join("/") === name,
      "Expected COFF object is not inside the canonical build root: " + name);
    const fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK | (fs.constants.O_NOFOLLOW || 0));
    try {
      const before = fs.fstatSync(fd, { bigint: true });
      if (!before.isFile() || before.size > BigInt(memberBytes)) { throw new Error("Expected bounded regular COFF object: " + name); }
      verifyOpenedPath(file, fd, "file");
      const payloads = coffPayloads(file);
      verifyOpenedPath(file, fd, "file");
      const sha256 = hashRegion(fd, 0, Number(before.size), buffer), after = fs.fstatSync(fd, { bigint: true });
      if (!sameFileState(before, after)) { throw new Error("Expected COFF object changed during archive audit: " + name); }
      expected.set(name, { path: name, sha256, bytes: Number(before.size) });
      // Keep the parser result live through validation; its bounded walk rejects malformed
      // x64 COFF and bigobj section tables before any archive payload can be accepted.
      if (!payloads.length) { throw new Error("Expected COFF object has no sections: " + name); }
    } finally { fs.closeSync(fd); }
  }

  const fd = fs.openSync(archivePath, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK | (fs.constants.O_NOFOLLOW || 0));
  try {
    const before = fs.fstatSync(fd, { bigint: true });
    if (!before.isFile() || before.size > BigInt(archiveBytes)) { throw new Error("Expected a bounded regular COFF archive"); }
    verifyOpenedPath(archivePath, fd, "file");
    const seen = new Set(); let count = 0;
    for (const member of members(fd)) {
      const name = member.name;
      checkBuild(name && name.length <= 4096 && !/[\\:\0]/.test(name) && !hasControlChar(name) && !path.posix.isAbsolute(name) &&
        !name.split("/").some(part => !part || part === "." || part === "..") && path.posix.normalize(name) === name && /\.obj$/i.test(name),
      "Unsafe COFF archive member path: " + name);
      if (seen.has(name)) { throw new Error("Duplicate COFF archive member: " + name); }
      const object = expected.get(name);
      if (!object) { throw new Error("Unexpected COFF archive member: " + name); }
      checkBuild(member.bytes === object.bytes && hashRegion(fd, member.offset, member.bytes, buffer) === object.sha256,
        "COFF archive member differs from compiled object: " + name);
      seen.add(name); count++;
      if (count > 100000) { throw new Error("COFF archive member budget exceeded"); }
    }
    if (seen.size !== expected.size) { throw new Error("COFF archive is missing expected object members"); }
    const digest = hashRegion(fd, 0, Number(before.size), buffer), after = fs.fstatSync(fd, { bigint: true });
    verifyOpenedPath(archivePath, fd, "file");
    if (!sameFileState(before, after)) { throw new Error("COFF archive changed during audit"); }
    return { members: count, objects: [ ...expected.values() ], archiveSha256: digest };
  } finally { fs.closeSync(fd); }
}

/** Digest actual symbol order/values, auxiliaries, section selection and raw relocations. Relocations retain their
 * symbol-table indices: equality proves that they still resolve to the same definition after applying only the admitted
 * name map. File offsets may change. @param {number} fd @param {Map<string, string>} names */
function metadata(fd, names) {
  const header = read(fd, 0, 56), big = header.readUInt16LE() === 0 && header.readUInt16LE(2) === 0xffff;
  const start = big ? 56 : 20, sections = big ? header.readUInt32LE(44) : header.readUInt16LE(2), symbols = header.readUInt32LE(big ? 48 : 8), count = header.readUInt32LE(big ? 52 : 12), width = big ? 20 : 18;
  if (!sections || sections > 100000 || !count || count > 2000000 || symbols < start + sections * 40 || symbols + count * width + 4 > fs.fstatSync(fd).size) { throw new Error("Invalid COFF member metadata bounds"); }
  const stringsAt = symbols + count * width, stringBytes = read(fd, stringsAt, 4).readUInt32LE();
  if (stringBytes < 4) { throw new Error("Invalid COFF string table"); }
  const strings = read(fd, stringsAt, stringBytes), hash = createHash("sha256");
  function longName(/** @type {number} */ offset) {
    const end = strings.indexOf(0, offset);
    if (offset < 4 || end < offset || end - offset > 16384) { throw new Error("Invalid COFF symbol string"); }
    return strings.toString("utf8", offset, end);
  }
  const table = Array.from({ length: sections }, (_, index) => read(fd, start + index * 40, 40));
  const sectionNames = table.map(section => {
    const end = section.subarray(0, 8).indexOf(0), name = section.toString("utf8", 0, end < 0 ? 8 : end);
    return /^\/\d+$/.test(name) ? longName(Number(name.slice(1))) : name;
  });
  const directiveIndex = sectionNames.indexOf(".drectve"), directiveSection = table[directiveIndex];
  if (sectionNames.filter(name => name === ".drectve").length > 1 || (directiveSection && directiveSection.readUInt16LE(32))) { throw new Error("Unsupported archive linker directive section"); }
  const directiveText = directiveSection ? read(fd, directiveSection.readUInt32LE(20), directiveSection.readUInt32LE(16)).toString("utf8") : "";
  const directive = { number: directiveIndex + 1, ...rewriteCoffDirectives(directiveText, names) };
  for (let index = 0; index < count;) {
    const record = read(fd, symbols + index * width, width), aux = record[width - 1] || 0, shortEnd = record.subarray(0, 8).indexOf(0);
    const name = record.readUInt32LE() === 0 ? longName(record.readUInt32LE(4)) : record.toString("utf8", 0, shortEnd < 0 ? 8 : shortEnd);
    hash.update(JSON.stringify(names.get(name) || name)); hash.update(record.subarray(8));
    if (index + aux >= count) { throw new Error("Invalid COFF auxiliary symbol count"); }
    if (aux) {
      const data = read(fd, symbols + (index + 1) * width, aux * width), section = big ? record.readInt32LE(12) : record.readInt16LE(12);
      // The section-definition auxiliary repeats the directive length. Normalize exactly
      // that field to the admitted replacement; COMDAT/unwind auxiliaries remain literal.
      if (directive.rewritten && name === ".drectve" && section === directive.number && record[width - 2] === 3 && aux === 1) { data.writeUInt32LE(Buffer.byteLength(directive.text)); }
      hash.update(data);
    } index += 1 + aux;
  }
  for (let index = 0; index < sections; index++) {
    const section = table[index], name = sectionNames[index];
    if (!section || name === undefined) { throw new Error("Missing COFF section metadata"); }
    if (index === directiveIndex && directive.rewritten) {
      section.writeUInt32LE(Buffer.byteLength(directive.text), 16);
    }
    hash.update(JSON.stringify(name)); hash.update(section.subarray(8, 20)); hash.update(section.subarray(32));
    const reloc = section.readUInt32LE(24), overflow = section.readUInt32LE(36) & 0x1000000;
    const relocations = overflow ? read(fd, reloc, 4).readUInt32LE() : section.readUInt16LE(32);
    if (relocations > 1000000 || (relocations && !reloc)) { throw new Error("Invalid COFF relocation bounds"); }
    if (relocations) { hash.update(read(fd, reloc, relocations * 10)); }
  }
  return { sha256: hash.digest("hex"), directive };
}

/** Independently check every transformed member without extracting an archive tree. Only two
 * private scratch files are reused, keeping memory and disk growth bounded by one object.
 * @param {string} input @param {string} output @param {Map<string, string>} names @param {string} scratch */
function verifyCoffArchive(input, output, names, scratch) {
  const descriptors = [], created = [], files = [ "before.obj", "after.obj" ].map(name => path.join(scratch, name));
  const hash = createHash("sha256"), empty = new Map(); let count = 0;
  try {
    for (const file of [ input, output ]) { descriptors.push(fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK)); }
    const fds = descriptors.slice();
    for (const file of files) { descriptors.push(fs.openSync(file, "wx+")); created.push(file); }
    const iterators = fds.map(fd => members(fd));
    for (;;) {
      const next = iterators.map(iterator => iterator.next()), a = next[0], b = next[1];
      if (!a || !b) { throw new Error("Missing archive iterator"); }
      if (a.done && b.done) { break; }
      if (a.done || b.done || a.value.name !== b.value.name) { throw new Error("COFF archive member order or identity changed"); }
      for (const [ index, member ] of [ a.value, b.value ].entries()) {
        const fd = descriptors[index + 2];
        if (fd === undefined || fds[index] === undefined) { throw new Error("Missing archive descriptor"); }
        fs.ftruncateSync(fd, 0); const data = read(fds[index], member.offset, member.bytes);
        if (fs.writeSync(fd, data, 0, data.length, 0) !== data.length) { throw new Error("Short COFF member staging write"); }
      }
      const left = coffPayloads(files[0] || ""), right = coffPayloads(files[1] || "");
      const leftFd = descriptors[2], rightFd = descriptors[3];
      if (leftFd === undefined || rightFd === undefined) { throw new Error("Missing staged COFF member"); }
      const before = metadata(leftFd, names), after = metadata(rightFd, empty), directive = before.directive;
      if (directive.rewritten) {
        const payload = left[directive.number - 1]; if (!payload) { throw new Error("Missing directive payload"); }
        payload.bytes = Buffer.byteLength(directive.text); payload.sha256 = createHash("sha256").update(directive.text).digest("hex");
      }
      if (JSON.stringify(left) !== JSON.stringify(right) || before.sha256 !== after.sha256 || directive.text !== after.directive.text) { throw new Error("COFF archive code/data/symbol/relocation preservation failed: " + a.value.name); }
      hash.update(JSON.stringify({ name: a.value.name, payloads: left, metadata: before.sha256 })); count++;
    }
  } finally {
    for (const fd of descriptors) { fs.closeSync(fd); }
    for (const file of created) { fs.unlinkSync(file); }
  }
  return { members: count, checkedMemberSha256: hash.digest("hex") };
}

/** Repair mapped linker text using the GPU object's section staging. Stream original member containers (including
 * duplicate names) into an empty-index scratch archive; LLVM regenerates its index. Only member size fields change
 * here, never names, ordering or object encoding. @param {string} archive @param {Map<string, string>} names
 * @param {string} scratch @param {(args: string[], label: string) => string} update */
function rewriteArchiveDirectives(archive, names, scratch, update) {
  const fd = fs.openSync(archive, "r"), staged = path.join(scratch, "directives"); fs.mkdirSync(staged);
  const original = path.join(staged, "original.obj"), fixed = path.join(staged, "fixed.obj"), packed = path.join(staged, "archive.lib");
  const writer = fs.openSync(packed, "wx"); let changed = 0, linkerMembers = 0;
  try {
    fs.writeFileSync(writer, "!<arch>\n");
    for (const member of rawMembers(fd)) {
      const header = read(fd, member.offset - 60, 60); let data = read(fd, member.offset, member.bytes);
      if ([ "/", "/SYM64/" ].includes(member.token)) {
        // Keep the format markers: two '/' members identify COFF's NUL-terminated name
        // table. Empty counts avoid retaining stale offsets; LLVM rebuilds the real index.
        if (++linkerMembers > 2) { throw new Error("Unsupported archive linker member count"); }
        data = Buffer.alloc(linkerMembers === 2 || member.token === "/SYM64/" ? 8 : 4);
        header.write(String(data.length).padEnd(10), 48, "ascii");
      } else if (member.token !== "//") {
        fs.writeFileSync(original, data, { flag: "wx" }); const object = fs.openSync(original, "r"); let directive;
        try { directive = metadata(object, names).directive; } finally { fs.closeSync(object); }
        if (directive.rewritten) {
          stageCoffDirectives(original, fixed, directive.number, directive.text); data = fs.readFileSync(fixed); fs.unlinkSync(fixed); changed++;
          if (data.length > memberBytes) { throw new Error("Rewritten archive member exceeds bounds"); }
          header.write(String(data.length).padEnd(10), 48, "ascii");
        }
        fs.unlinkSync(original);
      }
      fs.writeFileSync(writer, header); fs.writeFileSync(writer, data);
      if (data.length % 2) { fs.writeFileSync(writer, "\n"); }
      if (fs.fstatSync(writer).size > archiveBytes) { throw new Error("Rewritten archive exceeds bounds"); }
    }
  } finally { fs.closeSync(fd); fs.closeSync(writer); }
  // 's' alone skips an existing (here deliberately empty) index. A no-input replace writes
  // every original member back in order and forces a fresh, usable symbol index.
  if (changed) { update([ "--format=coff", "rs", packed ], "directives"); fs.renameSync(packed, archive); } else { fs.unlinkSync(packed); }
  fs.rmdirSync(staged); return changed;
}

/** Namespace only owned C++/LLVM definitions in a complete original compiler archive closure.
 * OS/CRT C imports and the explicit C bridge remain shared. LLVM objcopy rebuilds each archive
 * index; a streamed before/after audit proves that no code, data, COMDAT or unwind state changed.
 * This is build-time transformation, never runtime extraction or a replacement compiler list.
 * A narrow explicit symbol set also handles a private C helper in another static runtime;
 * all unselected names then stay unchanged. This never permits suppressing link collisions.
 * @param {{archives: string[], tools: {llvmObjcopy: string, llvmNm: string, llvmAr: string}, output: string, prefix: string, entryPoints: readonly string[], privateSymbols?: readonly string[]}} options */
function isolateCoffCompilerArchives({ archives, tools, output, prefix, entryPoints, privateSymbols }) {
  if (!boundedArray(archives, 1, 256) || archives.some(file => !coffAbsolutePath(file)) ||
      !coffAbsolutePath(output) || fs.existsSync(output) || !fs.statSync(path.dirname(output), { throwIfNoEntry: false })?.isDirectory() ||
      typeof prefix !== "string" || hasControlChar(prefix) || !/^[A-Za-z_][A-Za-z0-9_]{0,63}_$/.test(prefix) ||
      !boundedArray(entryPoints, 1, 1024) ||
      entryPoints.some(name => typeof name !== "string" || hasControlChar(name) || !/^[A-Za-z_][A-Za-z0-9_]*$/.test(name) || name.startsWith(prefix)) || new Set(entryPoints).size !== entryPoints.length ||
      !tools || !hasExactBuildFields(tools, [ "llvmAr", "llvmNm", "llvmObjcopy" ]) || !coffAbsolutePath(tools.llvmObjcopy) || !coffAbsolutePath(tools.llvmNm) || !coffAbsolutePath(tools.llvmAr)) { throw new Error("Invalid COFF compiler archive isolation options"); }
  if (privateSymbols !== undefined && (!boundedArray(privateSymbols, 1, 1000000) ||
      privateSymbols.some(name => typeof name !== "string" || !name || name.length > 4096 || /\s/.test(name) || hasControlChar(name) || entryPoints.includes(name)) ||
      new Set(privateSymbols).size !== privateSymbols.length)) { throw new Error("Invalid explicit private compiler symbols"); }
  const inputs = new Map(), toolsBefore = new Map(); let total = 0;
  for (const file of archives) {
    const stat = fs.statSync(file);
    if (!stat.isFile() || stat.size > archiveBytes || !/\.(?:lib|a)$/i.test(file)) { throw new Error("Expected bounded regular compiler archives"); }
    const fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK);
    try { if (!fs.fstatSync(fd).isFile() || read(fd, 0, 8).toString() !== "!<arch>\n") { throw new Error("Expected bounded regular compiler archives"); } } finally { fs.closeSync(fd); }
    if ((total += stat.size) > 2 ** 31) { throw new Error("COFF compiler archive closure exceeds bounds"); }
    inputs.set(file, fileHash(file));
  }
  if (new Set(archives.map(file => fs.realpathSync(file))).size !== archives.length || new Set(archives.map(file => path.basename(file).toLowerCase())).size !== archives.length) { throw new Error("Compiler archives must have distinct paths and names"); }
  for (const file of Object.values(tools)) {
    const stat = fs.statSync(file); if (!stat.isFile() || stat.size > archiveBytes) { throw new Error("LLVM tool exceeds bounds"); }
    toolsBefore.set(file, fileHash(file));
  }
  const sourceHashes = Object.fromEntries([ __filename, require.resolve("./build-source-inputs") ].map(file => [ file, fileHash(file) ]));
  fs.mkdirSync(output); let logs = 0;
  function run(/** @type {string} */ tool, /** @type {string[]} */ args, /** @type {string} */ label) {
    fs.writeFileSync(path.join(output, label + ".command.json"), JSON.stringify({ tool, args }) + "\n", { flag: "wx" });
    const result = spawnSync(tool, args, { encoding: "utf8", timeout: 120000, maxBuffer: 64 << 20 }), text = (result.stdout || "") + (result.stderr || "");
    if ((logs += Buffer.byteLength(text)) > diagnosticBytes) { throw new Error("COFF compiler archive diagnostics exceed bounds"); }
    fs.writeFileSync(path.join(output, label + ".log"), text, { flag: "wx" });
    checkCommand(result, () => "COFF compiler archive tool failed: " + label + ": " + text.slice(0, 2048));
    return result.stdout || "";
  }
  const definitions = new Set(), keep = new Set(entryPoints);
  for (const [ index, file ] of Object.values(tools).entries()) { if (!/\bLLVM\b/i.test(run(file, [ "--version" ], "tool-" + index))) { throw new Error("Compiler archive isolation requires LLVM tools"); } }
  for (const [ index, file ] of archives.entries()) {
    for (const line of run(tools.llvmNm, [ "-P", "-g", "--defined-only", file ], "definitions-" +
index).split(/\r?\n/)) {
      if (!line.trim() || /:\s*$/.test(line)) { continue; }
      const match = line.match(/^(\S+)\s+[A-Za-z]\s/), name = match?.[1];
      if (!name || name.length > 4096 || hasControlChar(name)) { throw new Error("Malformed COFF compiler definition"); }
      definitions.add(name); if (definitions.size > 1000000) {
        throw new Error("COFF compiler symbol budget exceeded");
      }
    }
  }
  checkBuild(!entryPoints.some(name => !definitions.has(name)), "Missing COFF compiler C bridge definition");
  if (privateSymbols?.some(name => !definitions.has(name))) { throw new Error("Missing explicit private compiler symbol"); }
  // A namespace substring misses MSVC operators, backreferences and LLVM's unnamespaced
  // internal classes. Isolate complete owned C++ definitions, not just '?...llvm...' spellings.
  const names = new Map((privateSymbols ? [ ...privateSymbols ].sort() : [ ...definitions ].sort().filter(name => !keep.has(name) && (name.startsWith("?") || /^LLVM[A-Z_]/.test(name) || name === "HandleAbort"))).map(name => [ name, prefix + name ]));
  if (!names.size || [ ...definitions ].some(name => name.startsWith(prefix))) { throw new Error("Empty or already isolated COFF compiler graph"); }
  const map = path.join(output, "rename.map");
  fs.writeFileSync(map, [ ...names ].map(([ from, to ]) => from + " " + to).join("\n") + "\n", { flag: "wx" });
  const transformed = [];
  for (const [ index, input ] of archives.entries()) {
    if (fileHash(input) !== inputs.get(input)) { throw new Error("Compiler archive changed before transformation"); }
    const selected = path.join(output, path.basename(input));
    run(tools.llvmObjcopy, [ "--redefine-syms=" + map, input, selected ], "isolate-" + index);
    const rewrittenMembers = rewriteArchiveDirectives(selected, names, output, (args, label) => run(tools.llvmAr, args, label + "-" + index));
    const sha256 = fileHash(selected), proof = verifyCoffArchive(input, selected, names, output);
    if (fileHash(input) !== inputs.get(input) || fileHash(selected) !== sha256) { throw new Error("Compiler archive changed during transformation audit"); }
    transformed.push({ input, inputSha256: inputs.get(input), output: selected, sha256, rewrittenMembers, ...proof });
  }
  for (const [ file, hash ] of [ ...inputs, ...toolsBefore, ...Object.entries(sourceHashes) ]) { if (fileHash(file) !== hash) { throw new Error("Compiler archive/tool/source changed during isolation"); } }
  const result = { version: 1, prefix, entryPoints, symbols: names.size, map, mapSha256: fileHash(map), transformed,
    toolHashes: Object.fromEntries(toolsBefore), sourceHashes, checks: { memberOrderPreserved: true, nonDirectivePayloadsPreserved: true, mappedDirectivesPreserved: true, symbolOrderPreserved: true, auxiliaryRecordsPreserved: true, relocationsPreserved: true },
    ...buildScopes.buildOnly };
  fs.writeFileSync(path.join(output, "result.json"), JSON.stringify(result, null, 2) + "\n", { flag: "wx" });
  return result;
}


// Compiler-specific algorithm graphs share the maintained public ABI, not their SYCL types or
// helper/COMDAT symbols. Generate its typed table from lib.h so there is no second API registry.
/** Parse only the maintained declaration subset; unexpected syntax must be reviewed, not guessed. */
function gpuDeclarations(/** @type {string} */ source) {
  const declarations = [ ...source.matchAll(/^MOM_SYCL_API ([\s\S]*?);/gm) ].map((match) => {
    const declaration = (match[1] || "").trim();
    const parsed = declaration.match(/^([\w:<>,*& \t\r\n]+?)\b([A-Za-z_]\w*)\(\s*([\s\S]*?)\s*\)\s*(noexcept)?$/);
    if (!parsed || /[(){};"'\\]/.test(parsed[3] || "")) { throw new Error("Unsupported maintained GPU declaration"); }
    // Parameter defaults belong only in lib.h. Removing only the supported literal avoids
    // accidentally reproducing a side effect or an ABI-affecting expression in generated code.
    const parameters = (parsed[3] || "").replace(/[=]\s*nullptr\b/g, "").trim();
    if (parameters.includes("=")) { throw new Error("Unsupported maintained GPU default argument"); }
    const args = [];
    let depth = 0, start = 0;
    for (let index = 0; index <= parameters.length; ++index) {
      const char = parameters[index];
      if (char === "<") { ++depth; } else if (char === ">") { --depth; }
      if (depth < 0) { throw new Error("Unbalanced maintained GPU parameter type"); }
      if ((char === "," && depth === 0) || index === parameters.length) {
        const parameter = parameters.slice(start, index).trim();
        if (parameter) {
          const name = parameter.match(/^[\w:<>,*&\s]+[\s*&]([A-Za-z_]\w*)(?:\[\d+\])?$/)?.[1];
          if (!name) { throw new Error("Unnamed or unsupported maintained GPU parameter"); }
          args.push(name);
        } else if (parameters) { throw new Error("Empty maintained GPU parameter"); }
        start = index + 1;
      }
    }
    if (depth || new Set(args).size !== args.length) { throw new Error("Unbalanced or duplicate maintained GPU parameters"); }
    return { name: parsed[2] || "", declaration: `${parsed[1]}${parsed[2]}(${parameters})${parsed[4] ? " noexcept" : ""}`, args };
  });
  const count = (source.match(/^MOM_SYCL_API /gm) || []).length;
  if (!count || declarations.length !== count || count > 64 || new Set(declarations.map((row) => row.name)).size !== count) {
    throw new Error("Incomplete or duplicate maintained GPU interface");
  }
  return declarations;
}

/** The C factory exposes only one immutable table; kernels and their owning runtime stay private. All participating
 * host graphs must share the C++ standard-library ABI, as checked by the real link/exception tests. No SYCL object or
 * compiler-specific type crosses this boundary. @param {string} source @param {string} factory */
function gpuTable(source, factory) {
  if (!/^mom_native_gpu_[a-z][a-z0-9_]{0,31}$/.test(factory)) { throw new Error("Invalid private GPU factory name"); }
  const entries = gpuDeclarations(source);
  const header = [ "// Generated from the maintained sycl/lib.h; no duplicate algorithm interface.", "#pragma once", '#include "sycl/lib.h"',
    "namespace mom::runtime {", "struct GpuTable {", ...entries.map(({ name }) => `  decltype(&::${name}) ${name};`), "};", "}",
    `extern "C" const mom::runtime::GpuTable* ${factory}();`, "" ].join("\n");
  const definition = [ '#include "gpu-table.h"', `extern "C" const mom::runtime::GpuTable* ${factory}() {`,
    `  static const mom::runtime::GpuTable table{${entries.map(({ name }) => `&::${name}`).join(", ")}};`, "  return &table;", "}", "" ].join("\n");
  return { entries, header, definition };
}

/** Generate only forwards to maintained implementations. The worker fixes its compiler once; no per-algorithm switch,
 * copied kernel body, dynamic library lookup or hot-loop policy logic. @param {string} source */
function gpuForwards(source) {
  return [ '#include "gpu-table.h"', '#include "runtime/gpu-dispatch.h"',
    ...gpuDeclarations(source).map(({ name, declaration, args }) => `${declaration} {\n` +
      (name === "sycl_cleanup" ? "  mom::runtime::cleanupGpu();\n" : `  return mom::runtime::selectedGpu().${name}(${args.join(", ")});\n`) + "}"), "" ].join("\n");
}

/** Build-only common boundary for original host graphs (plus DPC++'s registered images).
 * Both compilers use identical table generation and COMDAT isolation; only their input objects
 * differ. Runtime/driver/compiler-gate objects stay outside this graph, shared once per process.
 * @param {string} compiler @param {string} output @param {string[]} objects @param {string} factoryName
 * @param {(command: string, args: string[], label: string) => import('node:child_process').SpawnSyncReturns<string>} run */
function isolateGpuObjects(compiler, output, objects, factoryName, run) {
  const repo = path.resolve(__dirname, ".."), api = path.join(repo, "sycl/lib.h");
  const bridge = gpuTable(fs.readFileSync(api, "utf8"), factoryName);
  fs.writeFileSync(path.join(output, "gpu-table.h"), bridge.header, { flag: "wx" });
  const factory = path.join(output, "gpu-factory.cpp"), factoryObject = path.join(output, "gpu-factory.o");
  fs.writeFileSync(factory, bridge.definition, { flag: "wx" });
  checkBuild(run(compiler, [ "-std=c++20", "-O2", "-fPIC", "-I", repo, "-I", output, "-c", factory, "-o", factoryObject ], "factory").status === 0,
    "Maintained GPU factory did not compile");
  const raw = path.join(output, "gpu-graph.o");
  if (run("ld", [ "-r", ...objects, factoryObject, "-o", raw ], "partial-link").status !== 0) { throw new Error("Cannot retain complete GPU graph"); }
  const prefix = factoryName.replace("mom_native_gpu_", "mom_") + "_gpu_";
  const receipt = isolateCompilerObject(raw, path.join(output, "isolated"), { prefix, entryPoints: [ factoryName ]});
  return { ...receipt, factory: factoryName, apiSha256: fileHash(api) };
}

module.exports = { isolateCompilerObject, isolateCoffObjects, coffExternalFallbacks, rewriteCoffDirectives,
  stageCoffDirectives, coffSectionPayloads: coffPayloads, groupSignatures, isolateCoffCompilerArchives,
  verifyCoffArchive, auditCoffArchiveInputs, gpuDeclarations, gpuTable, gpuForwards, isolateGpuObjects };
