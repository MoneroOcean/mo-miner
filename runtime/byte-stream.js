"use strict";

const { EventEmitter } = require("node:events");
const { StringDecoder } = require("node:string_decoder");
const bytes = require("./bytes");

// Node's default stream high-water mark: write() reports backpressure at or above it, and "drain"
// follows once acknowledged writes bring the queue back below it.
const highWaterMark = 65536;
// Unacknowledged bytes are owned by the loop until it reports completion. Exceeding this cap is a
// caller bug (it ignored backpressure), so write() throws instead of queueing unbounded memory.
const maxQueuedBytes = 32 * 1024 * 1024;

/** Shared framing, decoding, backpressure, write queueing, and lifecycle for native Socket and Pipe streams.
 * Sockets hold writes in `pending` until ready (connected/authenticated) and record their first error,
 * while pipes submit directly and omit `pending`. */
class ByteStream extends EventEmitter {
  /** @param {"Socket" | "Pipe"} label
   * @param {{readable?: boolean, writable?: boolean, id?: number | null, pending?: boolean}} [options] */
  constructor(label, options = {}) {
    super();
    this.label = label;
    this.destroyed = false;
    this.closed = false;
    this.ending = false;
    this.writableLength = 0;
    /** @type {StringDecoder | null} */
    this.decoder = null;
    /** @type {Array<{size: number, callback?: (error?: Error) => void}>} */
    this.writes = [];
    /** Writes made before readiness; their bytes already count toward writableLength.
     * @type {Array<{data: Buffer, callback?: (error?: Error) => void}> | null} */
    this.pending = options.pending ? [] : null;
    /** @type {Error | undefined} */
    this.failure = undefined;
    /** The loop's handle: sockets and child pipes get it at creation, stdin when first read.
     * @type {number | null} */
    this.id = options.id ?? null;
    this.readable = Boolean(options.readable);
    this.writable = Boolean(options.writable);
  }

  /** @returns {boolean} */
  ready() { return true; }

  destroy() {
    if (!this.destroyed) {
      this.destroyed = true; this.writable = false; this.readable = false;
      if (this.id !== null) { globalThis.__momHandleClose(this.id); }
    }
    return this;
  }

  ref() { if (this.id !== null) { globalThis.__momHandleRef(this.id, true); } return this; }

  unref() { if (this.id !== null) { globalThis.__momHandleRef(this.id, false); } return this; }

  /** Ignore stale callbacks while allowing an error or close notification to finish teardown.
   * @param {string} event */
  ignoresEvent(event) { return this.closed || (this.destroyed && event !== "close" && event !== "error"); }

  /** Flush queued pre-readiness writes and any trailing shutdown once the stream is ready. */
  flushPending() {
    if (!this.pending) { return; }
    while (this.pending.length && !this.destroyed) {
      const entry = this.pending.shift();
      if (entry) { this.send(entry.data, entry.callback); }
    }
    if (!this.destroyed && this.ending && this.id !== null) { globalThis.__momTCPEnd(this.id); }
  }

  /** Submit one prepared Buffer directly to the loop, keeping error timing asynchronous.
   * @param {Buffer} data @param {((error?: Error) => void) | undefined} callback */
  send(data, callback) {
    this.writes.push({ size: data.length, ...(callback ? { callback } : {}) });
    try {
      return globalThis.__momTCPWrite(/** @type {number} */ (this.id), data);
    } catch (failure) {
      this.writes.pop();
      this.writableLength -= data.length;
      const error = failure instanceof Error ? failure : new Error(String(failure));
      this.failure ??= error;
      this.destroy();
      process.nextTick(() => { callback?.(this.failure); this.emit("error", this.failure); });
      return false;
    }
  }

  /** Refuse a write to a closed stream as Node does: the callback always gets the error, but only a stream
   * that was still open (ended or never writable) is destroyed and emits it; a destroyed one stays quiet.
   * @param {((error?: Error) => void) | undefined} callback */
  rejectWrite(callback) {
    const error = Object.assign(new Error(this.label + " is not writable"),
      { code: this.destroyed ? "ERR_STREAM_DESTROYED" : "ERR_STREAM_WRITE_AFTER_END" });
    process.nextTick(() => {
      callback?.(error);
      if (!this.destroyed) { this.destroy(); this.emit("error", error); }
    });
    return false;
  }

  /** @param {string | ArrayBufferView} data
   * @param {BufferEncoding | ((error?: Error) => void)} [encoding]
   * @param {(error?: Error) => void} [callback] */
  write(data, encoding, callback) {
    if (typeof encoding === "function") { callback = encoding; }
    if (this.destroyed || !this.writable) { return this.rejectWrite(callback); }
    const value = bytes(data, typeof encoding === "string" ? encoding : "utf8");
    if (value.length > maxQueuedBytes - this.writableLength) {
      throw new Error(this.label + " write queue exceeded 32 MiB");
    }
    this.writableLength += value.length;
    if (this.pending && !this.ready()) {
      this.pending.push({ data: value, ...(callback ? { callback } : {}) });
      return this.writableLength < highWaterMark;
    }
    return this.send(value, callback);
  }

  /** @param {string | ArrayBufferView} [data] */
  end(data) {
    if (data !== undefined) { this.write(data); }
    if (this.ending) { return this; }
    this.ending = true;
    this.writable = false;
    if (!this.destroyed && this.id !== null && this.ready()) { globalThis.__momTCPEnd(this.id); }
    return this;
  }

  /** Flush a partial multi-byte character before "end". */
  receiveEnd() {
    const tail = this.decoder?.end();
    if (tail) { this.emit("data", tail); }
    this.emit("end");
  }

  /** @param {string} event @param {unknown} [value] */
  receive(event, value) {
    if (this.ignoresEvent(event)) { return; }
    if (event === "data") {
      const buffer = Buffer.from(/** @type {ArrayBuffer} */ (value));
      const decoded = this.decoder ? this.decoder.write(buffer) : buffer;
      if (decoded.length) { this.emit("data", decoded); }
    } else if (event === "write") {
      const entry = this.writes.shift();
      const blocked = this.writableLength >= highWaterMark;
      this.writableLength -= entry?.size || 0;
      entry?.callback?.();
      if (blocked && this.writableLength < highWaterMark) { this.emit("drain"); }
    } else if (event === "error") {
      const error = value instanceof Error ? value : new Error(String(value));
      this.failure ??= error;
      this.emit("error", error);
    } else if (event === "end") {
      this.readable = false;
      this.writable = false;
      this.receiveEnd();
    } else if (event === "finish") {
      this.emit("finish");
    } else if (event === "close") {
      this.closed = true;
      this.destroyed = true;
      this.writable = false;
      this.readable = false;
      const error = this.failure || new Error(this.label + " closed before write completion");
      const outstanding = this.pending
        ? [ ...this.pending.splice(0), ...this.writes.splice(0) ]
        : this.writes.splice(0);
      this.writableLength = 0;
      for (const entry of outstanding) { entry.callback?.(error); }
      if (value === undefined) { this.emit("close"); } else { this.emit("close", value); }
    }
  }

  /** @param {BufferEncoding} encoding */
  setEncoding(encoding) { this.decoder = new StringDecoder(encoding); return this; }
}

module.exports = { ByteStream, highWaterMark };
