"use strict";

// The one table of fetched source revisions, archive URLs and SHA-256 pins (scripts/pins.json), frozen so that no consumer
// can change a pin for the others. Scripts read it only through `const { selectPin, selectPins } = require("./pins")` and
// calls with literal names: build-source-inputs.js finds those calls and binds exactly those entries into the identity of
// every recipe that lists the script, so a pin change rebuilds only the stages that read it.
/** @typedef {typeof import("./pins.json")} Pins */
/** @template T @param {T} value @returns {T} */
const freeze = value => {
  if (value && typeof value === "object") { Object.values(value).forEach(freeze); Object.freeze(value); }
  return value;
};

const pins = freeze(require("./pins.json"));

/** One pin group, such as every Git source. @template {keyof Pins} G @param {G} group @returns {Pins[G]} */
function selectPins(group) {
  if (!Object.hasOwn(pins, group)) { throw new Error("Unknown pin group: " + group); }
  return pins[group];
}

/** One pinned source. @template {keyof Pins} G @template {keyof Pins[G] & string} N @param {G} group @param {N} name
 * @returns {Pins[G][N]} */
function selectPin(group, name) {
  const entries = selectPins(group);
  if (!Object.hasOwn(entries, name)) { throw new Error(`Unknown pin: ${group}.${name}`); }
  return entries[name];
}

module.exports = { selectPin, selectPins };
