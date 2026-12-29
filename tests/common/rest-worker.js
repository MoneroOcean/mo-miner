"use strict";

// Every call owns a fresh worker, timeout and close state. GPU batch probes must wait for
// cooperative teardown even after a failed assertion, before starting another layout.
function runWorker(core, { steps = [], timeoutMs, timeoutMessage, onEvent, onComplete, setup, waitForClose = false }) {
  return new Promise((resolve, reject) => {
    let closed = false, failure, timer;
    const send = (command, payload) => worker.sendToCpp(command, payload);
    const close = () => {
      if (closed) { return; }
      closed = true;
      // For batch probes the deadline includes the time between close and completion.
      if (!waitForClose) { clearTimeout(timer); }
      worker.sendToCpp("close");
    };
    const fail = error => {
      failure ??= error instanceof Error ? error : new Error(String(error));
      close();
      if (!waitForClose) { reject(failure); }
    };
    const controls = { send, close, fail, isClosed: () => closed };
    const worker = new core.AsyncWorker(
      (name, values) => {
        try { onEvent?.(name, values, controls); } catch (error) { fail(error); }
      },
      () => {
        clearTimeout(timer);
        if (failure) { reject(failure); return; }
        try { onComplete?.(controls); resolve(); } catch (error) { reject(error); }
      },
      error => { clearTimeout(timer); reject(failure ?? error); }
    );
    if (timeoutMs !== undefined) {
      timer = setTimeout(() => {
        const message = typeof timeoutMessage === "function" ? timeoutMessage() : timeoutMessage;
        fail(new Error(message || "Native worker timed out"));
      }, timeoutMs);
    }
    setup?.(controls);
    for (const [ command, payload ] of steps) { send(command, payload); }
  });
}

module.exports = { runWorker };
