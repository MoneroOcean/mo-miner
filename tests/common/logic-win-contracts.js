"use strict";

const assert = require("node:assert/strict");

// Only select the named fields. Each expected value, including nested arrays and objects,
// must match in full. Use assertProperties for reference identity.
function assertFields(actual, expected, label = "", compare = assert.deepEqual) {
  for (const [ field, value ] of Object.entries(expected)) {
    compare(actual[field], value, label ? `${label}.${field}` : field);
  }
}

function assertProperties(actual, expected) {
  assertFields(actual, expected, "", assert.equal);
}

// Membership checks keep the exact argv tokens separate from patterns over joined command lines.
function assertIncludes(actual, required, forbidden = []) {
  for (const item of required) { assert.equal(actual.includes(item), true, `Missing ${item}`); }
  for (const item of forbidden) { assert.equal(actual.includes(item), false, `Unexpected ${item}`); }
}

function assertMatches(text, patterns) {
  for (const pattern of patterns) { assert.match(text, pattern); }
}

module.exports = { assertFields, assertProperties, assertIncludes, assertMatches };
