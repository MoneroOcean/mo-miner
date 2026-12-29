"use strict";

const assert = require("node:assert/strict");
const { mock } = require("node:test");
const { hashTests } = require("../vectors");

// Loaded as the addon by the real fishhash-batch.js --worker child.
const delay = Number(process.argv[4]);
const mismatch = process.argv[5] === "mismatch";
const digest = "a".repeat(64);
mock.timers.enable({ apis: [ "setTimeout" ]});

class AsyncWorker {
  constructor(progress, complete, error) {
    this.progress = progress;
    this.complete = complete;
    this.error = error;
    this.closes = 0;
  }

  sendToCpp(command, job) {
    if (command === "job" && job.algo === "qpow") {
      const last = hashTests.findLast(vector => vector.job.algo === "qpow");
      const [ hash, mix_hash ] = last.expected.split(" ");
      for (const suffix of [ "f9", "fa", "fe", "ff" ]) {
        this.progress("result", { nonce: "f".repeat(14) + suffix, hash, mix_hash });
      }
      this.progress("last_nonce", { nonce: "f".repeat(16) });
    } else if (command === "job") {
      this.progress("result", { nonce: "0000000000000001", hash: digest });
    } else if (command === "test") {
      this.progress("test", { result: mismatch ? "b".repeat(64) : digest });
    } else if (command === "close") {
      ++this.closes;
      mock.timers.tick(delay);
      setImmediate(() => {
        assert.equal(this.closes, 1);
        assert.equal(process.exitCode, undefined, "probe failed before teardown finished");
        if (mismatch) { this.error(new Error("Teardown failed")); } else { this.complete(); }
      });
    }
  }
}

module.exports = { AsyncWorker };
