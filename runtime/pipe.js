"use strict";

const { ByteStream } = require("./byte-stream");

// One-direction process pipes use the loop's existing owned stream/write machinery. Stdin is
// opened lazily: an unused input stream must neither steal fd 0 nor keep the controller alive.
class Pipe extends ByteStream {
  /** @param {boolean} readable @param {number | null} [id] */
  constructor(readable, id = null) {
    super("Pipe", { readable, writable: !readable, id });
    this.readable = readable;
    /** @type {"initial" | "paused" | "reading"} */
    this.flowState = "initial";
    this.on("newListener", (name) => {
      if (name === "data" && this.flowState !== "paused") { this.resume(); }
    });
  }

  resume() {
    if (this.readable && !this.destroyed && this.flowState !== "reading") {
      this.flowState = "reading";
      this.id ??= globalThis.__momStdinOpen((event, value) => this.receive(event, value));
      // Stdin that the event loop cannot poll (a file or /dev/null) reads as empty, ending on a later turn.
      if (this.id === null) { this.readable = false; process.nextTick(() => this.receiveEnd()); return this; }
      globalThis.__momPipeRead(this.id, true);
    }
    return this;
  }

  pause() {
    if (this.readable && !this.destroyed && this.flowState !== "paused") {
      const stop = this.flowState === "reading";
      this.flowState = "paused";
      if (stop && this.id !== null) { globalThis.__momPipeRead(this.id, false); }
    }
    return this;
  }
}

module.exports = Pipe;
