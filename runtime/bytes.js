"use strict";

/** Normalize the controller's Buffer/string/view inputs without losing a view's offset or size.
 * Only strings and actual ArrayBuffer views may cross the native byte-pointer boundary.
 * @param {unknown} value @param {BufferEncoding} [encoding] */
module.exports = function bytes(value, encoding) {
  if (typeof value === "string") { return Buffer.from(value, encoding); }
  if (!ArrayBuffer.isView(value)) {
    throw Object.assign(new TypeError("Expected string, Buffer or ArrayBuffer view"), { code: "ERR_INVALID_ARG_TYPE" });
  }
  // The standalone Buffer polyfill recognizes its marker even on a plain object.
  if (Buffer.isBuffer(value)) { return value; }
  return Buffer.from(value.buffer, value.byteOffset, value.byteLength);
};
