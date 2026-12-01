"use strict";

const { EventEmitter } = require("node:events");
const { StringDecoder } = require("node:string_decoder");

// Node's default stream high-water mark: write() reports backpressure at or above it, and "drain"
// follows once acknowledged writes bring the queue back below it.
const highWaterMark = 65536;
// Unacknowledged bytes are owned by the loop until it reports completion. Exceeding this cap is a
// caller bug (it ignored backpressure), so write() throws instead of queueing unbounded memory.
const maxQueuedBytes = 32 * 1024 * 1024;

/** Read decoding and acknowledged-write accounting shared by native sockets and process pipes.
 * The loop acknowledges every accepted write with one "write" event, in submission order, so a
 * FIFO of sizes tracks writableLength. Enqueue, error and close semantics stay per subclass:
 * sockets hold writes until connected/authenticated and fail queued callbacks with the first
 * socket error, while pipes submit at once and fail them with a fixed close error. */
class ByteStream extends EventEmitter {
  constructor() {
    super();
    this.destroyed = false;
    this.closed = false;
    this.ending = false;
    this.writableLength = 0;
    /** @type {StringDecoder | null} */
    this.decoder = null;
    /** @type {Array<{size: number, callback?: (error?: Error) => void}>} */
    this.writes = [];
    /** The loop's handle: sockets and child pipes get it at creation, stdin when first read.
     * @type {number | null} */
    this.id = null;
    this.readable = false;
    this.writable = false;
  }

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

  /** Queue optional end data and report whether end was already requested.
   * @template T @param {T | undefined} data @param {(value: T) => unknown} write */
  writeEndData(data, write) {
    if (data !== undefined) { write(data); }
    if (this.ending) { return true; }
    this.ending = true;
    return false;
  }

  /** Refuse a write to a closed stream as Node does: the callback always gets the error, but only a stream
   * that was still open (ended or never writable) is destroyed and emits it; a destroyed one stays quiet.
   * @param {string} label @param {((error?: Error) => void) | undefined} callback */
  rejectWrite(label, callback) {
    const error = Object.assign(new Error(label + " is not writable"),
      { code: this.destroyed ? "ERR_STREAM_DESTROYED" : "ERR_STREAM_WRITE_AFTER_END" });
    process.nextTick(() => {
      callback?.(error);
      if (!this.destroyed) { this.destroy(); this.emit("error", error); }
    });
    return false;
  }

  /** Emit one received chunk, decoded when setEncoding selected an encoding. @param {unknown} value */
  receiveData(value) {
    const buffer = Buffer.from(/** @type {ArrayBuffer} */ (value));
    const decoded = this.decoder ? this.decoder.write(buffer) : buffer;
    if (decoded.length) { this.emit("data", decoded); }
  }

  /** Retire the oldest write; its callback runs before any resulting "drain". */
  receiveWrite() {
    const entry = this.writes.shift();
    const blocked = this.writableLength >= highWaterMark;
    this.writableLength -= entry?.size || 0;
    entry?.callback?.();
    if (blocked && this.writableLength < highWaterMark) { this.emit("drain"); }
  }

  /** Flush a partial multi-byte character before "end". */
  receiveEnd() {
    const tail = this.decoder?.end();
    if (tail) { this.emit("data", tail); }
    this.emit("end");
  }

  /** Count bytes the caller is queueing. @param {number} size @param {string} label */
  reserve(size, label) {
    if (size > maxQueuedBytes - this.writableLength) { throw new Error(label + " write queue exceeded 32 MiB"); }
    this.writableLength += size;
  }

  /** @param {BufferEncoding} encoding */
  setEncoding(encoding) { this.decoder = new StringDecoder(encoding); return this; }
}

module.exports = { ByteStream, highWaterMark };
