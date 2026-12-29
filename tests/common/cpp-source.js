"use strict";

const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const { plainTempDir } = require("./fs-fixture");

const nativeFixturesDir = path.join(__dirname, "../native");

// Braces in comments, string literals and raw strings must not delimit an extracted fixture.
const literalOrBrace = /\/\*[\s\S]*?\*\/|\/\/[^\n]*|R"([^()\\\s]{0,16})\([\s\S]*?\)\1"|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|[{}]/g;

// Follow private fragments for source-based fixtures, leaving SDK headers and conditionals to C++.
function readSyclSource(file) {
  return fs.readFileSync(file, "utf8").replace(/^#include "([^"/]+\.inc)"\s*$/gm,
    (_, include) => readSyclSource(path.join(path.dirname(file), include)));
}

// Match a declaration by its tokens so whitespace and line wrapping in the source do not matter.
function declarationPattern(declaration) {
  const tokens = declaration.trim().match(/[A-Za-z0-9_]+|\S/g);
  assert.ok(tokens, "Empty C++ declaration anchor");
  return tokens.map((token, index) => {
    const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (index === 0) { return escaped; }
    const previous = tokens[index - 1] ?? "";
    return (/\w$/.test(previous) && /^\w/.test(token) ? "\\s+" : "\\s*") + escaped;
  }).join("");
}

// Raw strings stay searchable because CUDA/HIP device sources are embedded in them.
function commentRanges(source) {
  const ranges = [];
  for (const token of source.matchAll(literalOrBrace)) {
    if (token[0].startsWith("/")) { ranges.push([ token.index, token.index + token[0].length ]); }
  }
  return ranges;
}

// A function template is only compilable with its header, so include one that precedes it,
// possibly separated by a purpose comment.
function templateStart(source, start) {
  const header = /template\s*<[^{};]*>(?:\s|\/\/[^\n]*|\/\*[\s\S]*?\*\/)*$/
    .exec(source.slice(Math.max(0, start - 1024), start));
  if (!header) { return start; }
  const begin = start - header[0].length;
  return source.lastIndexOf("\n", begin - 1) + 1;
}

/**
 * Extract one complete declaration body: the anchor (with exactly its own leading indentation)
 * must start one line outside comments, and the result runs from that line, or its
 * template header, to the matching brace. Whitespace between anchor tokens is not significant.
 */
function extractCppBlock(source, declaration) {
  const comments = commentRanges(source);
  // Indentation reflects nesting, so the anchor's own leading indentation must match exactly.
  const indentation = /^[ \t]*/.exec(declaration)?.[0] ?? "";
  // A short template header may share the anchor's line; templateStart then finds nothing earlier.
  const anchor = new RegExp(`^${indentation}(?:template\\s*<[^{};\\n]*>\\s*)?${declarationPattern(declaration)}`, "gm");
  const matches = [ ...source.matchAll(anchor) ]
    .filter(({ index }) => !comments.some(([ begin, end ]) => index >= begin && index < end));
  assert.equal(matches.length, 1, `Missing or ambiguous C++ declaration: ${declaration}`);
  const match = matches[0];
  assert.ok(match);
  const first = templateStart(source, match.index);
  const tokens = new RegExp(literalOrBrace.source, "g");
  tokens.lastIndex = match.index;
  let depth = 0;
  for (let token = tokens.exec(source); token; token = tokens.exec(source)) {
    if (token[0] === "{") {
      ++depth;
    } else if (token[0] === "}") {
      assert.ok(depth > 0, declaration);
      if (--depth === 0) { return source.slice(first, tokens.lastIndex) + "\n"; }
    }
  }
  assert.fail(`Missing closing C++ body: ${declaration}`);
}

function extractBetween(source, start, end, { uniqueStart = false, inclusiveEnd = false } = {}) {
  const first = source.indexOf(start);
  assert.ok(first >= 0, start);
  if (uniqueStart) { assert.equal(source.indexOf(start, first + start.length), -1, start); }
  const last = source.indexOf(end, first + start.length);
  assert.ok(last > first, end);
  return source.slice(first, inclusiveEnd ? last + end.length : last);
}

function extractBlocks(source, declarations, separator = "") {
  return declarations.map(declaration => extractCppBlock(source, declaration)).join(separator);
}

function writeFiles(directory, files) {
  for (const [ name, content ] of Object.entries(files)) {
    fs.writeFileSync(path.join(directory, name), content);
  }
}

// Runs a command, asserts a clean exit, and returns the result for the caller's own checks.
function spawnOk(command, args, options, label) {
  const result = spawnSync(command, args, options);
  assert.equal(result.error, undefined, label);
  assert.equal(result.signal, null, label);
  const output = [ result.stdout, result.stderr ].filter(Boolean).join("\n");
  assert.equal(result.status, 0, [ label, output ].filter(Boolean).join(": "));
  return result;
}

function expectRun(executable, args = [], { status = 0, stdout, stderr, combined, ...options } = {}) {
  const result = spawnSync(executable, args, { encoding: "utf8", ...options });
  assert.equal(result.error, undefined, result.error?.message);
  assert.equal(result.signal, null, result.stderr);
  assert.equal(result.status, status, result.stdout + result.stderr);
  const check = (actual, expected) => {
    if (expected instanceof RegExp) { assert.match(actual, expected); } else if (expected !== undefined) {
      assert.equal(actual, expected);
    }
  };
  check(result.stdout, stdout);
  check(result.stderr, stderr);
  check(result.stdout + result.stderr, combined);
  return result;
}

// Keep flag order explicit. Some probes deliberately omit warnings, optimization or a timeout.
const cppWarnings = [ "-Wall", "-Wextra", "-Werror" ];
const noPie = process.platform === "linux" ? [ "-fno-pie", "-no-pie" ] : [];
const asanFlags = [ "-fsanitize=address", "-fsanitize-address-use-after-scope", "-fno-omit-frame-pointer", ...noPie ];
const cpp17 = {
  O0: [ "-std=c++17", "-O0", ...cppWarnings, "-pedantic" ],
  O1: [ "-std=c++17", "-O1", ...cppWarnings, "-pedantic" ],
  O2: [ "-std=c++17", "-O2", ...cppWarnings, "-pedantic" ],
};
const asanFixtureFlags = [ ...cpp17.O1, ...asanFlags ];

function cppFixture(t, prefix, file, binary, copy = file) {
  const fixture = plainTempDir(t, prefix), source = path.join(fixture, copy);
  fs.copyFileSync(path.join(nativeFixturesDir, file), source);
  return { fixture, source, executable: path.join(fixture, binary) };
}

// Generated probes keep the source and executable together in the caller's private test directory.
function writeCppProbe(directory, name, body, options) {
  const executable = path.join(directory, name), source = executable + ".cpp";
  fs.writeFileSync(source, Array.isArray(body) ? body.join("\n") : body, options);
  return { source, executable };
}

function compileCpp(executable, args, timeout, compiler = "c++") {
  spawnOk(compiler, [ ...args, "-I", nativeFixturesDir, "-o", executable ], { encoding: "utf8", timeout });
  return executable;
}

// Only for successful, no-argument probes. Mutants and conditional failures check their own results.
function runCpp(executable, args, { compileTimeout, compiler, stdout, ...run } = {}) {
  compileCpp(executable, args, compileTimeout, compiler);
  const result = spawnOk(executable, [], { encoding: "utf8", ...run });
  if (stdout !== undefined) { assert.equal(result.stdout, stdout); }
  return result;
}

// Shell fixtures: `node tests/common/cpp-source.js FILE DECLARATION...` prints each block in order.
if (require.main === module) {
  const [ file, ...declarations ] = process.argv.slice(2);
  if (!file || declarations.length === 0) {
    process.stderr.write("usage: cpp-source.js FILE DECLARATION...\n");
    process.exit(2);
  }
  const source = fs.readFileSync(file, "utf8");
  process.stdout.write(declarations.map(declaration => extractCppBlock(source, declaration)).join(""));
}

module.exports = {
  asanFixtureFlags,
  asanFlags,
  compileCpp,
  cpp17,
  cppFixture,
  cppWarnings,
  expectRun,
  extractBetween,
  extractBlocks,
  extractCppBlock,
  noPie,
  readSyclSource,
  runCpp,
  spawnOk,
  writeCppProbe,
  writeFiles,
};
