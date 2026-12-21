"use strict";

const { ByteStream } = require("./byte-stream");

// Native mode alone resolves node:net here. Controller/pool sources and Engineering Mode remain
// unchanged. OS handles stay private integers; all callbacks run on the language runtime thread.
class Socket extends ByteStream {
  /** @param {{host: string, port: number, autoSelectFamilyAttemptTimeout?: number | null}} options */
  constructor(options) {
    super("Socket", { readable: true, writable: true, pending: true });
    this.connecting = true;
    const requestedTimeout = options.autoSelectFamilyAttemptTimeout;
    if (requestedTimeout !== undefined && requestedTimeout !== null &&
        (typeof requestedTimeout !== "number" || !Number.isInteger(requestedTimeout) ||
         requestedTimeout < 1 || requestedTimeout > 2147483647)) {
      throw Object.assign(new RangeError("The value of autoSelectFamilyAttemptTimeout is out of range"), {
        code: "ERR_OUT_OF_RANGE",
      });
    }
    const attemptTimeout = requestedTimeout === undefined || requestedTimeout === null
      ? requestedTimeout : Math.max(requestedTimeout, 10);
    this.id = globalThis.__momTCPConnect(options.host, options.port,
      (event, value) => this.receive(event, value), attemptTimeout);
  }

  /** @override @param {string} event @param {unknown} [value] */
  receive(event, value) {
    if (this.ignoresEvent(event)) { return; }
    if (event === "connect") {
      this.connecting = false;
      this.flushPending();
      this.emit("connect");
    } else {
      if (event === "close") { this.connecting = false; }
      super.receive(event, value);
    }
  }

  // TLS overrides readiness until authentication completes, even after TCP emits connect.
  /** @override */
  ready() { return !this.connecting; }
}

/** @param {{host: string, port: number}} options @param {() => void} [callback] */
function connect(options, callback) {
  const socket = new Socket(options);
  if (callback) { socket.once("connect", callback); }
  return socket;
}

/** @param {unknown} value */
function isIP(value) {
  // Native mode deliberately accepts only strings; this avoids coercing arbitrary objects while
  // preserving the maintained controller's literal-host call path.
  return typeof value === "string" ? globalThis.__momIsIP(value) : 0;
}

module.exports = { Socket, connect, isIP };
