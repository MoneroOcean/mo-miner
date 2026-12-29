"use strict";

// Which vendored xmrig files can a build reach? Seeds are the files binding.gyp names (any target, any platform
// branch); every #include and MASM include is followed regardless of preprocessor conditions, so a file counts as
// reached if any configuration could compile it. After an upstream update, `node scripts/vendored-closure.js` lists the
// imported files no build uses; tests/vendored-closure.js keeps the tree at exactly the reachable set.
const fs = require("node:fs"), path = require("node:path");

const repoRoot = path.resolve(__dirname, "..");
// Kept although nothing includes them: the licences of vendored subdirectories.
const allowedUnreached = [ "xmrig/3rdparty/argon2/LICENSE", "xmrig/crypto/randomx/blake2/avx2/LICENSE" ];
const includeLine = /^[ \t]*(?:#[ \t]*include[ \t]*[<"]([^>"\n]+)[>"]|include[ \t]+([^\s;]+))/gim;

/** @param {string} root @param {string} relative @returns {"file" | "dir" | undefined} */
function kind(root, relative) {
  const stat = fs.statSync(path.join(root, relative), { throwIfNoEntry: false });
  return stat?.isFile() ? "file" : stat?.isDirectory() ? "dir" : undefined;
}

/** @param {string} directory @param {string} root @returns {string[]} repo-relative files below directory */
function listFiles(directory, root) {
  return fs.readdirSync(path.join(root, directory), { withFileTypes: true }).flatMap(entry => entry.isDirectory()
    ? listFiles(path.posix.join(directory, entry.name), root) : [ path.posix.join(directory, entry.name) ]);
}

/** Unconditional quoted includes in reached xmrig/ sources whose target does not exist in root.
 * @param {string} root @param {string[]} reached @param {string[]} includeDirs @returns {string[]} */
function missingIncludes(root, reached, includeDirs) {
  /** @type {string[]} */ const missing = [];
  for (const file of reached) {
    if (!file.startsWith("xmrig/")) { continue; }
    const lines = fs.readFileSync(path.join(root, file), "latin1").replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, "").split(/\r?\n/);
    let depth = 0, guardSeen = false;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i] || "", guard = !guardSeen && line.match(/^[ \t]*#[ \t]*ifndef[ \t]+(\w+)/);
      if (guard && lines.slice(i + 1, i + 4).some(l => new RegExp(`^[ \\t]*#[ \\t]*define[ \\t]+${guard[1]}\\b`).test(l))) {
        guardSeen = true; depth = -1;
      } else if (/^[ \t]*#/.test(line)) { guardSeen = true; }
      if (/^[ \t]*#[ \t]*if(?:def|ndef)?\b/.test(line)) { depth++; continue; }
      if (/^[ \t]*#[ \t]*endif\b/.test(line)) { depth = Math.max(0, depth - 1); continue; }
      const match = depth <= 0 && line.match(/^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"/);
      if (match && ![ path.posix.dirname(file), ...includeDirs ].some(d => kind(root, path.posix.join(d, match[1] || "")) === "file")) {
        missing.push(`${file}:${i + 1}: #include "${match[1]}"`);
      }
    }
  }
  return missing;
}

/** @param {string} [root] @returns {{ reached: string[], unreached: string[], missing: string[] }} xmrig/ files, repo-relative */
function vendoredClosure(root = repoRoot) {
  /** @type {string[]} */
  const strings = [];
  /** @param {unknown} value */
  const walk = value => {
    if (typeof value === "string") { strings.push(path.posix.normalize(value)); } else if (value && typeof value === "object") {
      Object.values(value).forEach(walk);
    }
  };
  walk(JSON.parse(fs.readFileSync(path.join(root, "binding.gyp"), "utf8").replace(/^[ \t]*#.*$/gm, "")));
  // Flags, variables and conditions are not paths; neither is anything leaving the checkout.
  strings.splice(0, strings.length, ...strings.filter(name => /^[\w.][\w./+-]*$/.test(name) && !name.startsWith("..")));
  const includeDirs = [ ".", ...new Set(strings.filter(name => kind(root, name) === "dir")) ];
  const reached = new Set(strings.filter(name => kind(root, name) === "file"));
  for (const file of reached) { // a Set iterates over entries added during the loop: a worklist to the fixed point
    for (const match of fs.readFileSync(path.join(root, file), "latin1").matchAll(includeLine)) {
      const name = match[1] || match[2] || "";
      const found = [ path.posix.dirname(file), ...includeDirs ].map(dir => path.posix.join(dir, name))
        .find(candidate => kind(root, candidate) === "file");
      if (found) { reached.add(found); }
    }
  }
  const vendored = listFiles("xmrig", root).sort();
  return {
    reached: vendored.filter(file => reached.has(file)),
    unreached: vendored.filter(file => !reached.has(file)),
    missing: missingIncludes(root, [ ...reached ], includeDirs),
  };
}

module.exports = { allowedUnreached, vendoredClosure };

if (require.main === module) {
  const { reached, unreached, missing } = vendoredClosure();
  const extra = unreached.filter(file => !allowedUnreached.includes(file));
  console.log(`${reached.length} vendored files reached, ${unreached.length} unreached, ${missing.length} missing`);
  for (const file of extra) { console.log(`unreached: ${file}`); }
  for (const item of missing) { console.log(`missing: ${item}`); }
  process.exitCode = extra.length || missing.length ? 1 : 0;
}
