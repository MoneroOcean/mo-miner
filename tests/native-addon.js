"use strict";

const assert = require("node:assert/strict");
const childProcess = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test.describe("Native addon contracts", {concurrency: false}, () => {
  const root = path.join(__dirname, "..");
  // Source launches share the production resolver. Packages omit helper.js and their gate has
  // already selected MOM_NATIVE_PATH together with its runtime directory.
  const addonPath = fs.existsSync(path.join(root, "helper.js"))
    ? require("../helper").prepare_native_core_path()
    : process.env["MOM_NATIVE_PATH"] || path.join(root, "build",
      process.platform === "win32" ? "win" : "lin", "Release", "mom.node");
  const core = require(addonPath);
  const noop = () => undefined;

  /** @typedef {{message?: string | undefined, nonce?: string | undefined, result?: string | undefined, job_id?: string | undefined, hash?: string | undefined, [key: string]: string | undefined}} NativeValues */

  /** @param {unknown} [values] */
  function closeWorker(values) {
    return new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(noop, resolve, reject);
      worker.sendToCpp("close", values);
    });
  }

  test.describe("Asynchronous callback exceptions", () => {
    for (const kind of ["progress", "complete"]) {
      for (const [name, expression] of [["Error", 'new Error("EXPECTED_CALLBACK_FAILURE")'],
        ["string", '"EXPECTED_CALLBACK_FAILURE"'], ["number", "42"], ["null", "null"], ["undefined", "undefined"]]) {
        test(`${kind} callback propagates uncaught ${name} rather than swallowing it`, () => {
          const script = `const core = require(${JSON.stringify(addonPath)});
            const fail = () => { throw ${expression}; };
            const worker = new core.AsyncWorker(${kind === "progress" ? "fail" : "() => undefined"},
              ${kind === "complete" ? "fail" : "() => undefined"}, fail);
            worker.sendToCpp(${JSON.stringify(kind === "progress" ? "unknown-command" : "close")});`;
          const result = childProcess.spawnSync(process.execPath, ["-e", script], {encoding: "utf8", timeout: 5000});
          assert.equal(result.error, undefined, result.stderr);
          assert.equal(result.signal, null, result.stderr);
          assert.equal(result.status, 1, result.stderr);
          assert.doesNotMatch(result.stderr, /DEP0168|Uncaught Node-API callback exception detected/);
        });
      }
      test(`${kind} callback honors a JS uncaughtException handler and permits clean close`, () => {
        const script = `const core = require(${JSON.stringify(addonPath)});
          const expected = new Error("EXPECTED_CALLBACK_FAILURE");
          const fail = () => {throw expected;};
          let worker;
          process.once("uncaughtException", (error) => {
            if (error !== expected) throw new Error("Wrong exception identity");
            console.log("handled");
            ${kind === "progress" ? 'worker.sendToCpp("close");' : ""}
          });
          worker = new core.AsyncWorker(${kind === "progress" ? "fail" : "() => undefined"},
            ${kind === "complete" ? "fail" : '() => console.log("complete")'}, fail);
          worker.sendToCpp(${JSON.stringify(kind === "progress" ? "unknown-command" : "close")});`;
        const result = childProcess.spawnSync(process.execPath, ["-e", script], {encoding: "utf8", timeout: 5000});
        assert.equal(result.error, undefined, result.stderr);
        assert.equal(result.signal, null, result.stderr);
        assert.equal(result.status, 0, result.stderr);
        assert.equal(result.stdout.trim(), kind === "progress" ? "handled\ncomplete" : "handled");
        assert.doesNotMatch(result.stderr, /DEP0168|Uncaught Node-API callback exception detected/);
      });
    }
  });

  test("native addon validates callback arguments", () => {
    assert.throws(
      () => new core.AsyncWorker(noop, noop),
      /requires progress, complete, and error callbacks/
    );
    assert.throws(
      () => new core.AsyncWorker(1, noop, noop),
      /callbacks must be functions/
    );
  });

  test("native addon accepts omitted, undefined, and null message values", {timeout: 5000}, async () => {
    await closeWorker();
    await closeWorker(undefined);
    await closeWorker(null);
  });

  test("native addon rejects invalid message argument types without aborting", {timeout: 5000}, async () => {
    await new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(noop, resolve, reject);
      assert.throws(() => worker.sendToCpp(1, {}), /message name must be a string/);
      assert.throws(() => worker.sendToCpp("pause", 1), /values must be an object/);
      worker.sendToCpp("close");
    });
  });

  test("native worker rejects odd-length target hex", {timeout: 5000}, async () => {
    let message = "";
    await new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          if (name !== "error") {
            return;
          }
          if (typeof values.message !== "string") {throw new Error("Native error omitted its message");}
          message = values.message;
          worker.sendToCpp("close");
        },
        resolve,
        reject
      );
      worker.sendToCpp("job", {
        job_id: "odd-target",
        job_token: "token",
        pool_id: "pool",
        target: "abc",
        worker_id: "worker",
      });
    });
    assert.match(message, /Bad target hex/);
  });

  test("native worker rejects unknown commands", {timeout: 5000}, async () => {
    let message = "";
    await new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          if (name !== "error") {
            return;
          }
          if (typeof values.message !== "string") {throw new Error("Native error omitted its message");}
          message = values.message;
          worker.sendToCpp("close");
        },
        resolve,
        reject
      );
      worker.sendToCpp("future_command");
    });
    assert.equal(message, "Message processing exception: Unknown native command: future_command");
  });

  test("native worker survives a standard-library exception while processing a command", {timeout: 10000}, async () => {
    /** @type {string[]} */
    const events = [];
    await new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          events.push(name === "error" ? "error:" + values.message : name);
          // The worker must keep accepting commands after the failure.
          if (name === "error") {worker.sendToCpp("test", {algo: "cn/0", blob_hex: "00".repeat(76), dev: "cpu"});}
          if (name === "test") {worker.sendToCpp("close");}
        },
        resolve,
        reject
      );
      // A missing required key makes std::map::at throw std::out_of_range, not a string.
      worker.sendToCpp("test", {algo: "cn/0", blob_hex: "00".repeat(76)});
    });
    assert.equal(events.length, 2, events.join(", "));
    assert.match(events[0] || "", /^error:Message processing exception: /);
    assert.equal(events[1], "test");
  });

  test("native worker reports the replaced job's progress when the new job is rejected", {timeout: 10000}, async () => {
    const job = {
      algo: "cn/0", blob_hex: "00".repeat(76), dev: "cpu", noncebytes: 4, nonceoffset: 39,
      pool_id: "pool", target: "01000000", worker_id: "worker",
    };
    /** @type {{name: string, values: NativeValues}[]} */
    const events = [];
    await new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          events.push({name, values});
          if (name === "error") {worker.sendToCpp("close");}
        },
        resolve,
        reject
      );
      worker.sendToCpp("job", {...job, job_id: "first", job_token: "first-token", nonce: "0", thread_num: 1});
      // Let the first job hash a few batches, then replace it with a job whose initial nonce wraps.
      setTimeout(() => worker.sendToCpp("job", {
        ...job, job_id: "second", job_token: "second-token", nonce: "fffffffe", thread_id: 3, thread_num: 4,
      }), 500);
    });
    const lastNonces = events.filter(event => event.name === "last_nonce").map(event => event.values);
    assert.equal(lastNonces.length, 1, JSON.stringify(events));
    assert.equal(lastNonces[0]?.job_id, "first");
    assert.notEqual(Number.parseInt(lastNonces[0]?.nonce || "0", 16), 0);
    assert.match(events.find(event => event.name === "error")?.values.message || "", /Initial worker nonce overflows/);
  });

  test("native worker keeps the current job when a new job fails early validation", {timeout: 10000}, async () => {
    /** @type {{name: string, values: NativeValues}[]} */
    const events = [];
    await new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          events.push({name, values});
          // Let the untouched first job hash a little longer before closing.
          if (name === "error") {setTimeout(() => worker.sendToCpp("close"), 200);}
        },
        resolve,
        reject
      );
      worker.sendToCpp("job", {
        algo: "cn/0", blob_hex: "00".repeat(76), dev: "cpu", job_id: "first", job_token: "first-token",
        nonce: "0", noncebytes: 4, nonceoffset: 39, pool_id: "pool", target: "01000000", thread_num: 1,
        worker_id: "worker",
      });
      // The RandomX initial-range check rejects this job before set_job() stops the first one.
      setTimeout(() => worker.sendToCpp("job", {
        algo: "rx/0", blob_hex: "00".repeat(39) + "000000ab", dev: "cpu*2", job_id: "second",
        job_token: "second-token", nicehash_mask: "000000ff", nonce: "ffffff00", noncebytes: 4, nonceoffset: 39,
        pool_id: "pool", seed_hex: "00".repeat(32), target: "ffffffff", thread_num: 1, worker_id: "worker",
      }), 300);
    });
    assert.match(events.find(event => event.name === "error")?.values.message || "", /Initial RandomX worker nonce overflows/);
    const lastNonces = events.filter(event => event.name === "last_nonce").map(event => event.values);
    assert.equal(lastNonces.length, 1, JSON.stringify(events));
    assert.equal(lastNonces[0]?.job_id, "first");
    assert.notEqual(Number.parseInt(lastNonces[0]?.nonce || "0", 16), 0);
  });

  test("native worker delivers progress before completion and rejects posts after close", {
    timeout: 5000,
  }, async () => {
  /** @type {string[]} */
    const events = [];
    await new Promise((resolve, reject) => {
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name) => events.push(name),
        resolve,
        reject
      );
      worker.sendToCpp("job", {});
      worker.sendToCpp("close");
      assert.throws(() => worker.sendToCpp("pause"), /AsyncWorker is stopped/);
    });
    assert.deepEqual(events, ["error"]);
  });

  test("native addon does not exit after an invalid exitNow code", () => {
    assert.throws(() => core.exitNow("bad"), /code must be a number/);
  });

  // Job validation runs before any device is touched, so these need no GPU. Each worker starts with a
  // pause: Core::prepare configures SYCL for a first GPU job (KawPoW options, C29 device checks), and a
  // CPU-only Windows addon has no SYCL DLL to load.
  const job = {job_id: "invalid", job_token: "token", pool_id: "pool", worker_id: "worker", thread_num: 1};
  for (const {name, command, values, error} of [
    {name: "batching solvers that process one header per dispatch", command: "test", error: /Single-header solvers require intensity 1/,
      values: {algo: "beamhash3", blob_hex: "00".repeat(44), dev: "gpu1", intensity: 2, noncebytes: 8, nonceoffset: 32}},
    {name: "GPU launch depth in the device string", command: "test", error: /GPU intensity must use the explicit job intensity field/,
      values: {algo: "kawpow", blob_hex: "00".repeat(40), dev: "gpu1*2", noncebytes: 8, nonceoffset: 32}},
    {name: "batched cycle solvers", command: "test", error: /Cycle solvers require batch size 1/,
      values: {algo: "c29", blob_hex: "00".repeat(40), dev: "gpu1", intensity: 2}},
    {name: "a C30 proof size other than 42", command: "test", error: /c30 requires proof size 42/,
      values: {algo: "c30", blob_hex: "00".repeat(32), dev: "gpu1", intensity: 1, proofsize: 32}},
    {name: "a nonce beyond the input blob", command: "test", error: /Nonce falls outside input blob/,
      values: {algo: "cn/0", blob_hex: "00".repeat(40), dev: "cpu", noncebytes: 4, nonceoffset: 39}},
    {name: "a GhostRider batch other than eight", command: "test", error: /Bad CPU batch/,
      values: {algo: "ghostrider", blob_hex: "00".repeat(80), dev: "cpu*2"}},
    {name: "a CryptoNight batch beyond the widest CPU kernel", command: "test", error: /Bad CPU batch/,
      values: {algo: "cn/0", blob_hex: "00".repeat(76), dev: "cpu*6"}},
    {name: "a malformed PearlHash base target", command: "job", error: /Bad PearlHash base target hex/,
      values: {...job, algo: "pearlhash", target: "ffffffff", pearlhash_base_target: "zz"}},
  ]) {
    test(`native worker rejects ${name}`, {timeout: 5000}, async () => {
      let message = "";
      await new Promise((resolve, reject) => {
        const worker = new core.AsyncWorker(
          (/** @type {string} */ event, /** @type {NativeValues} */ reported) => {
            if (event !== "error") {return;}
            if (typeof reported.message !== "string") {throw new Error("Native error omitted its message");}
            message = reported.message;
            worker.sendToCpp("close");
          },
          resolve,
          reject
        );
        worker.sendToCpp("pause");
        worker.sendToCpp(command, values);
      });
      assert.match(message, error);
    });
  }

  test("native worker lifecycle neither hangs idle nor exits before completion", () => {
    const load = `const core = require(${JSON.stringify(addonPath)}); const noop = () => undefined;`;
    const idle = childProcess.spawnSync(
      process.execPath,
      ["-e", `${load} new core.AsyncWorker(noop, noop, noop);`],
      {timeout: 5000}
    );
    assert.equal(idle.error, undefined);
    assert.equal(idle.status, 0);

    const started = childProcess.spawnSync(
      process.execPath,
      ["-e", `${load}
      const worker = new core.AsyncWorker(
        noop,
        () => console.log("complete"),
        (error) => { throw error; }
      );
      worker.sendToCpp("close");`],
      {encoding: "utf8", timeout: 5000}
    );
    assert.equal(started.error, undefined);
    assert.equal(started.status, 0);
    assert.equal(started.stdout.trim(), "complete");
  });

  test("native worker joins RandomX threads when collected without close", () => {
    const load = `const core = require(${JSON.stringify(addonPath)});`;
    const result = childProcess.spawnSync(
      process.execPath,
      ["--expose-gc", "-e", `${load}
      const events = [];
      let worker = new core.AsyncWorker(
        (name) => {
          if (name !== "test") throw new Error("Unexpected native event: " + name);
          events.push(name);
          worker = null;
          global.gc();
        },
        () => {
          events.push("complete");
          console.log(events.join(","));
        },
        (error) => { throw error; }
      );
      worker.sendToCpp("test", {
        algo: "rx/0",
        blob_hex: "00".repeat(43),
        dev: "cpu",
        noncebytes: 4,
        nonceoffset: 39,
        seed_hex: "00".repeat(32),
      });`],
      {encoding: "utf8", timeout: 15000}
    );
    assert.equal(result.error, undefined);
    assert.equal(result.signal, null, result.stderr);
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stdout.trim(), "test,complete");
  });

  // Worker creation also reserves environment capacity for later SYCL option updates; that must
  // leave SYCL_PROGRAM_COMPILE_OPTIONS unset, since DPC++ treats an empty value as an override.
  test("native worker leaves SYCL options unset and sizes panthera RandomX memory", {
    skip: process.platform === "linux" ? false : "reads Linux /proc virtual memory",
    timeout: 60000,
  }, () => {
    const load = `const core = require(${JSON.stringify(addonPath)});`;
    const result = childProcess.spawnSync(
      process.execPath,
      ["-e", `${load}
      const fs = require("node:fs");
      const virtualKiB = () => Number(
        /^VmSize:\\s+(\\d+) kB$/m.exec(fs.readFileSync("/proc/self/status", "utf8"))[1]);
      const before = virtualKiB();
      const worker = new core.AsyncWorker(
        (name, values) => {
          if (name === "error") throw new Error(values.message);
          if (name !== "test") return;
          console.log(virtualKiB() - before, "SYCL_PROGRAM_COMPILE_OPTIONS" in process.env);
          worker.sendToCpp("close");
        },
        () => undefined,
        (error) => { throw error; }
      );
      worker.sendToCpp("test", {
        algo: "panthera",
        blob_hex: "00".repeat(43),
        dev: "cpu",
        noncebytes: 4,
        nonceoffset: 39,
        seed_hex: "00".repeat(32),
      });`],
      {encoding: "utf8", timeout: 55000, env: {...process.env, SYCL_PROGRAM_COMPILE_OPTIONS: undefined}}
    );
    assert.equal(result.error, undefined);
    assert.equal(result.status, 0, result.stderr);
    const [grown, optionsSet] = result.stdout.trim().split(" ");
    // Panthera needs a 128 MiB cache and 64 MiB dataset, not rx/0's 256 MiB + 2 GiB maxima.
    const grownKiB = Number(grown);
    assert.ok(grownKiB > 0 && grownKiB < 1024 * 1024, `VmSize grew by ${grown} KiB`);
    assert.equal(optionsSet, "false");
  });

  test("native worker rejects unavailable CPU batches and remains retryable", {timeout: 10000}, () => {
    const job = {
      algo: "argon2/chukwa",
      blob_hex: "0305A0DBD6BF05CF16E503F3A66F78007CBF34144332ECBFC22ED95C8700383B309ACE1923A0964B" +
      "00000008BA939A62724C0D7581FCE5761E9D8A0E6A1C3F924FDD8493D1115649C05EB601",
      dev: "cpu",
      noncebytes: 4,
      nonceoffset: 39,
    };
    const expected = "c158a105ae75c7561cfd029083a47a87653d51f914128e21c1971d8b10c49034";
    const result = childProcess.spawnSync(process.execPath, ["-e", `
    const assert = require("node:assert/strict");
    const core = require(${JSON.stringify(addonPath)});
    const job = ${JSON.stringify(job)};
    const events = [];
    let phase = "unsupported";
    const worker = new core.AsyncWorker((name, values) => {
      if (name === "error") {
        assert.equal(phase, "unsupported");
        assert.equal(values.message,
          "Message processing exception: Unsupported CPU algorithm/batch combination");
        events.push("error");
        phase = "valid";
        worker.sendToCpp("test", job);
      } else {
        assert.equal(name, "test");
        assert.equal(phase, "valid");
        assert.equal(values.result, ${JSON.stringify(expected)});
        events.push("test");
        phase = "done";
        worker.sendToCpp("close");
      }
    }, () => {
      clearTimeout(deadline);
      assert.equal(phase, "done");
      events.push("complete");
      console.log(JSON.stringify(events));
    }, (error) => { throw error; });
    const deadline = setTimeout(() => worker.sendToCpp("close"), 5000);
    worker.sendToCpp("test", {...job, dev: "cpu*2"});
  `], {encoding: "utf8", timeout: 8000});
    assert.equal(result.error, undefined);
    assert.equal(result.signal, null, result.stderr);
    assert.equal(result.status, 0, result.stderr);
    assert.deepEqual(JSON.parse(result.stdout), ["error", "test", "complete"]);
  });

  test("native mining resets benchmark state and processes the final nonce batch", {
    timeout: 5000,
  }, async () => {
  /** @type {string[]} */
    const results = [];
    /** @type {string[]} */
    const errors = [];
    const job = {
      algo: "cn/0",
      blob_hex: "54686973206973206120746573742054686973206973" +
      "20612074657374205468697320697320612074657374",
      dev: "cpu*2",
      job_id: "final-batch",
      job_token: "token",
      nonce: "fffffffe",
      noncebytes: "4",
      nonceoffset: "39",
      pool_id: "pool",
      target: "ffffffff",
      worker_id: "worker",
    };
    await new Promise((resolve, reject) => {
      let closeRequested = false;
      const close = () => {
        if (closeRequested) {
          return;
        }
        closeRequested = true;
        worker.sendToCpp("close");
      };
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          if (name === "result") {
            if (typeof values.nonce !== "string") {throw new Error("Native result omitted its nonce");}
            results.push(values.nonce);
            // The old wrapping path keeps mining at zero instead of reporting exhaustion.
            if (results.length === 3) {
              close();
            }
          } else if (name === "error") {
            if (typeof values.message !== "string") {throw new Error("Native error omitted its message");}
            errors.push(values.message);
            close();
          }
        },
        () => {
          clearTimeout(timeout);
          resolve(undefined);
        },
        reject
      );
      // Queue both modes together so same-input reuse cannot inherit an untracked bench cursor.
      worker.sendToCpp("bench", job);
      worker.sendToCpp("job", job);
      const timeout = setTimeout(close, 1000);
    });
    assert.deepEqual(results, ["fffffffe", "ffffffff"]);
    assert.deepEqual(errors, ["Nonce overflow"]);
  });

  for (const {algo, replacementIntervalMs, deadlineMs, timeoutMs} of [
    {algo: "cn/0", replacementIntervalMs: 5000, deadlineMs: 14000, timeoutMs: 20000},
    {algo: "rx/arq", replacementIntervalMs: 2000, deadlineMs: 30000, timeoutMs: 40000},
  ]) {
    test(`native benchmark keeps hashrate window across changed input ${algo}`,
      {timeout: timeoutMs}, async () => {
        const job = {
          algo,
          blob_hex: "00".repeat(43),
          dev: "cpu*2",
          nonce: "0",
          noncebytes: 4,
          nonceoffset: 39,
          ...(algo === "rx/arq" ? {seed_hex: "00".repeat(32)} : {}),
        };
        /** @type {number | undefined} */
        let hashrate;
        await new Promise((resolve, reject) => {
          let closed = false;
          let failed = false;
          let replacementNumber = 0;
          const close = () => {
            if (closed) {return;}
            closed = true;
            clearInterval(replacementTimer);
            clearTimeout(deadline);
            worker.sendToCpp("close");
          };
          /** @param {Error} error */
          const fail = (error) => {
            if (failed) {return;}
            failed = true;
            close();
            reject(error);
          };
          const worker = new core.AsyncWorker(
            (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
              try {
                if (name === "hashrate") {
                  const rate = Number(values["hashrate"]);
                  if (Number.isFinite(rate) && rate > 0) {
                    hashrate = rate;
                    close();
                  }
                } else if (name === "error") {
                  const message = typeof values.message === "string"
                    ? values.message : "Native error omitted its message";
                  fail(new Error(message));
                }
              } catch (error) {
                fail(error instanceof Error ? error : new Error(String(error)));
              }
            },
            () => {
              clearInterval(replacementTimer);
              clearTimeout(deadline);
              if (failed) {
                return;
              }
              if (hashrate === undefined) {
                failed = true;
                reject(new Error("Native benchmark closed before reporting hashrate"));
              } else {
                resolve(undefined);
              }
            },
            (/** @type {Error} */ error) => fail(error)
          );
          const replacementTimer = setInterval(() => {
            if (closed) {return;}
            if (algo !== "rx/arq") {clearInterval(replacementTimer);}
            replacementNumber = replacementNumber % 255 + 1;
            const byte = replacementNumber.toString(16).padStart(2, "0");
            worker.sendToCpp("bench", {...job, blob_hex: byte.repeat(43)});
          }, replacementIntervalMs);
          const deadline = setTimeout(() => {
            fail(new Error("Native benchmark hashrate timed out"));
          }, deadlineMs);
          worker.sendToCpp("bench", job);
        });
        if (hashrate === undefined) {throw new Error("Native benchmark omitted its hashrate");}
        assert.ok(Number.isFinite(hashrate));
        assert.ok(hashrate > 0);
      });
  }

  test("native allocation failures leave CPU jobs retryable", {timeout: 15000}, async () => {
    for (const retry of [false, true]) {
    /** @type {string[]} */
      const results = [];
      /** @type {string[]} */
      const errors = [];
      const cpuJob = {
        algo: "cn/0",
        blob_hex: "54686973206973206120746573742054686973206973" +
        "20612074657374205468697320697320612074657374",
        dev: "cpu*2",
        job_id: "allocation-recovery",
        job_token: "token",
        nonce: "fffffffe",
        noncebytes: "4",
        nonceoffset: "39",
        pool_id: "pool",
        target: "ffffffff",
        worker_id: "worker",
      };
      const gpuJob = {...cpuJob, algo: "cn/gpu", dev: "gpu1", intensity: 16777216};
      const expectedError = "Message processing exception: Requested allocation is too large";

      await new Promise((resolve, reject) => {
        let phase = "cpu";
        let closeRequested = false;
        let failed = false;
        const close = () => {
          if (closeRequested) {
            return;
          }
          closeRequested = true;
          worker.sendToCpp("close");
        };
        /**
       * @param {Error} error
       * @param {boolean} shouldClose
       */
        const fail = (error, shouldClose) => {
          if (failed) {
            return;
          }
          failed = true;
          clearTimeout(timeout);
          if (shouldClose) {
            close();
          }
          reject(error);
        };
        const worker = new core.AsyncWorker(
          (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
            try {
              if (name === "test") {
                if (typeof values.result !== "string" || values.result.length === 0) {
                  throw new Error("Native test result was empty");
                }
                if (phase === "cpu") {
                  results.push(values.result);
                  phase = "gpu";
                  worker.sendToCpp("test", gpuJob);
                } else {
                  assert.equal(phase, "retry");
                  results.push(values.result);
                  phase = "done";
                  close();
                }
              } else if (name === "error") {
                assert.equal(phase, "gpu");
                assert.equal(values.message, expectedError);
                errors.push(values.message);
                if (retry) {
                  phase = "retry";
                  worker.sendToCpp("test", cpuJob);
                } else {
                  phase = "done";
                  close();
                }
              } else {
                throw new Error("Unexpected native event: " + name);
              }
            } catch (error) {
              fail(error instanceof Error ? error : new Error(String(error)), true);
            }
          },
          () => {
            clearTimeout(timeout);
            if (!failed && phase !== "done") {
              fail(new Error("Native allocation recovery completed during " + phase), false);
            } else if (!failed) {
              resolve(undefined);
            }
          },
          (/** @type {Error} */ error) => fail(error, false)
        );
        const timeout = setTimeout(() => {
          fail(new Error("Native allocation recovery timed out during " + phase), true);
        }, 5000);
        worker.sendToCpp("test", cpuJob);
      });

      assert.deepEqual(errors, [expectedError]);
      assert.equal(results.length, retry ? 2 : 1);
      assert.ok(results[0]);
      if (retry) {
        assert.equal(results[0], results[1]);
      }
    }
  });

  for (const {noncebytes, nonces} of [
    {noncebytes: 4, nonces: ["abfffffc", "abfffffd", "abfffffe", "abffffff"]},
    {noncebytes: 8, nonces: [
      "abfffffffffffffc", "abfffffffffffffd", "abfffffffffffffe", "abffffffffffffff",
    ]},
  ]) {
    test(`native CPU/CN ${noncebytes}-byte protected-prefix nonce batches reach overflow`, {
      timeout: 5000,
    }, async () => {
    /** @type {string[]} */
      const results = [];
      /** @type {string[]} */
      const errors = [];
      const job = {
        algo: "cn/0",
        blob_hex: "00".repeat(39 + noncebytes),
        dev: "cpu*2",
        job_id: `protected-prefix-${noncebytes}`,
        job_token: "token",
        nicehash_mask: "ff" + "00".repeat(noncebytes - 1),
        nonce: nonces[0],
        noncebytes,
        nonceoffset: "39",
        pool_id: "pool",
        target: "ffffffff",
        worker_id: "worker",
      };
      await new Promise((resolve, reject) => {
        let overflow = false;
        let timedOut = false;
        const worker = new core.AsyncWorker(
          (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
            if (name === "result") {
              if (typeof values.nonce !== "string") {throw new Error("Native result omitted its nonce");}
              results.push(values.nonce);
            } else if (name === "error") {
              const message = typeof values.message === "string"
                ? values.message : "Native error omitted its message";
              errors.push(message);
              if (message === "Nonce overflow") {
                overflow = true;
                worker.sendToCpp("close");
              }
            }
          },
          () => {
            clearTimeout(timeout);
            if (timedOut) {
              reject(new Error("Protected-prefix nonce test timed out"));
            } else if (!overflow) {
              reject(new Error("Protected-prefix nonce test completed before overflow"));
            } else {
              resolve(undefined);
            }
          },
          (/** @type {Error} */ error) => {
            clearTimeout(timeout);
            reject(error);
          }
        );
        const timeout = setTimeout(() => {
          if (!overflow) {
            timedOut = true;
            worker.sendToCpp("close");
          }
        }, 1000);
        worker.sendToCpp("job", job);
      });
      assert.deepEqual(results, nonces);
      assert.deepEqual(errors, ["Nonce overflow"]);
    });
  }

  test("native NiceHash generic four-byte lanes preserve their trailing nonce slot", {
    timeout: 10000,
  }, async () => {
    for (const {thread_id, nonces} of [
      {thread_id: 0, nonces: ["fffff8ab", "fffffaab", "fffffcab", "fffffeab"]},
      {thread_id: 1, nonces: ["fffff9ab", "fffffbab", "fffffdab", "ffffffab"]},
    ]) {
    /** @type {string[]} */
      const results = [];
      /** @type {string[]} */
      const errors = [];
      /** @type {string | undefined} */
      let lastNonce;
      const job = {
        algo: "cn/0",
        blob_hex: "00".repeat(39) + "000000ab",
        dev: "cpu*2",
        job_id: `trailing-slot-${thread_id}`,
        job_token: "token",
        nicehash_mask: "000000ff",
        nonce: "fffff800",
        noncebytes: 4,
        nonceoffset: 39,
        pool_id: "pool",
        target: "ffffffff",
        thread_id,
        thread_num: 2,
        worker_id: "worker",
      };
      await new Promise((resolve, reject) => {
        let closed = false;
        let expectedHash = "";
        let phase = "hash";
        const expectedLastNonce = nonces.at(-1);
        const close = () => {
          if (closed) {return;}
          closed = true;
          clearTimeout(timeout);
          worker.sendToCpp("close");
        };
        const worker = new core.AsyncWorker(
          (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
            try {
              if (phase === "hash" && name === "test") {
                if (typeof values.result !== "string" || values.result.length === 0) {
                  throw new Error("Native test result was empty");
                }
                expectedHash = values.result;
                phase = "mining";
                worker.sendToCpp("job", job);
              } else if (phase === "mining" && name === "result") {
                if (typeof values.nonce !== "string") {
                  throw new Error("Native result omitted its nonce");
                }
                if (values.nonce === nonces[0] && values.hash !== expectedHash) {
                  throw new Error("Native result hash did not match its nonce-bearing blob");
                }
                results.push(values.nonce);
              } else if (phase === "mining" && name === "error") {
                if (typeof values.message !== "string") {
                  throw new Error("Native error omitted its message");
                }
                errors.push(values.message);
                if (values.message === "Nonce overflow") {close();}
              } else if (closed && name === "last_nonce") {
                if (typeof values.nonce !== "string") {
                  throw new Error("Native last_nonce omitted its nonce");
                }
                assert.equal(values.nonce, expectedLastNonce);
                if (values["pool_id"] !== undefined) {assert.equal(values["pool_id"], job.pool_id);}
                if (values.job_id !== undefined) {assert.equal(values.job_id, job.job_id);}
                if (values["job_token"] !== undefined) {assert.equal(values["job_token"], job.job_token);}
                if (lastNonce !== undefined) {
                  throw new Error("Native emitted duplicate last_nonce");
                }
                lastNonce = values.nonce;
              } else {
                throw new Error("Unexpected native event: " + name);
              }
            } catch (error) {
              if (!closed) {close();}
              reject(error instanceof Error ? error : new Error(String(error)));
            }
          },
          () => resolve(undefined),
          reject
        );
        const timeout = setTimeout(() => {
          if (!closed) {close();}
          reject(new Error(`Trailing-slot worker ${thread_id} timed out`));
        }, 5000);
        worker.sendToCpp("test", {
          algo: "cn/0",
          blob_hex: "00".repeat(39) + nonces[0],
          dev: "cpu",
          noncebytes: 4,
          nonceoffset: 39,
        });
      });
      assert.deepEqual(results, nonces);
      assert.deepEqual(errors, ["Nonce overflow"]);
      assert.equal(lastNonce, nonces.at(-1));
    }
  });

  test("native NiceHash generic four-byte replacement ignores a stale supplied slot", {
    timeout: 5000,
  }, async () => {
  /** @type {string[]} */
    const results = [];
    /** @type {string[]} */
    const errors = [];
    /** @type {string | undefined} */
    let lastNonce;
    const job = {
      algo: "cn/0",
      blob_hex: "00".repeat(39) + "000000ab",
      dev: "cpu",
      job_id: "trailing-slot-stale",
      job_token: "token",
      nicehash_mask: "000000ff",
      nonce: "ffffffcd",
      noncebytes: 4,
      nonceoffset: 39,
      pool_id: "pool",
      target: "ffffffff",
      worker_id: "worker",
    };
    const expectedLastNonce = "ffffffab";
    await new Promise((resolve, reject) => {
      let closed = false;
      const close = () => {
        if (closed) {return;}
        closed = true;
        clearTimeout(timeout);
        worker.sendToCpp("close");
      };
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          try {
            if (name === "result") {
              if (typeof values.nonce !== "string") {
                throw new Error("Native result omitted its nonce");
              }
              results.push(values.nonce);
            } else if (name === "error") {
              if (typeof values.message !== "string") {
                throw new Error("Native error omitted its message");
              }
              errors.push(values.message);
              if (values.message === "Nonce overflow") {close();}
            } else if (closed && name === "last_nonce") {
              if (typeof values.nonce !== "string") {
                throw new Error("Native last_nonce omitted its nonce");
              }
              assert.equal(values.nonce, expectedLastNonce);
              if (values["pool_id"] !== undefined) {assert.equal(values["pool_id"], job.pool_id);}
              if (values.job_id !== undefined) {assert.equal(values.job_id, job.job_id);}
              if (values["job_token"] !== undefined) {assert.equal(values["job_token"], job.job_token);}
              if (lastNonce !== undefined) {
                throw new Error("Native emitted duplicate last_nonce");
              }
              lastNonce = values.nonce;
            } else {
              throw new Error("Unexpected native event: " + name);
            }
          } catch (error) {
            if (!closed) {close();}
            reject(error instanceof Error ? error : new Error(String(error)));
          }
        },
        () => resolve(undefined),
        reject
      );
      const timeout = setTimeout(() => {
        if (!closed) {close();}
        reject(new Error("Stale-slot worker timed out"));
      }, 2500);
      worker.sendToCpp("job", job);
    });
    assert.deepEqual(results, ["ffffffab"]);
    assert.deepEqual(errors, ["Nonce overflow"]);
    assert.equal(lastNonce, expectedLastNonce);
  });

  test("native RandomX trailing nonce slots finish two counters", {timeout: 30000}, async () => {
  /** @type {string[]} */
    const results = [];
    /** @type {string[]} */
    const errors = [];
    /** @type {string[]} */
    const lastNonces = [];
    const job = {
      algo: "rx/0",
      blob_hex: "00".repeat(39) + "000000ab",
      dev: "cpu*2",
      job_id: "rx-trailing-slot",
      job_token: "token",
      nicehash_mask: "000000ff",
      nonce: "fffff800",
      noncebytes: 4,
      nonceoffset: 39,
      pool_id: "pool",
      seed_hex: "00".repeat(32),
      target: "ffffffff",
      thread_id: 0,
      thread_num: 2,
      worker_id: "worker",
    };
    await new Promise((resolve, reject) => {
      let closed = false;
      const close = () => {
        if (closed) {return;}
        closed = true;
        clearTimeout(timeout);
        worker.sendToCpp("close");
      };
      const finished = () => results.length === 4 && errors.length === 1 && lastNonces.length === 2;
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          try {
            if (name === "result" || name === "last_nonce") {
              if (typeof values.nonce !== "string") {
                throw new Error(`Native ${name} omitted its nonce`);
              }
              (name === "result" ? results : lastNonces).push(values.nonce);
              if (finished()) {close();}
            } else if (name === "error") {
              if (typeof values.message !== "string") {
                throw new Error("Native error omitted its message");
              }
              errors.push(values.message);
              if (finished()) {close();}
            } else {
              throw new Error("Unexpected native event: " + name);
            }
          } catch (error) {
            if (!closed) {close();}
            reject(error instanceof Error ? error : new Error(String(error)));
          }
        },
        () => resolve(undefined),
        reject
      );
      const timeout = setTimeout(() => {
        if (!closed) {close();}
        reject(new Error("RandomX trailing-slot worker timed out"));
      }, 20000);
      worker.sendToCpp("job", job);
    });
    assert.deepEqual(results.sort(), ["fffff8ab", "fffff9ab", "fffffcab", "fffffdab"]);
    // Each exhausted lane records its final hashed nonce; the worker reports exhaustion once.
    assert.deepEqual(lastNonces.sort(), ["fffffcab", "fffffdab"]);
    assert.deepEqual(errors, ["Nonce overflow"]);
  });

  test("native RandomX rejects scaled initial and step overflow", {timeout: 5000}, async () => {
    const baseJob = {
      algo: "rx/0",
      blob_hex: "00".repeat(39) + "000000ab",
      job_id: "rx-invalid-range",
      job_token: "token",
      nicehash_mask: "000000ff",
      noncebytes: 4,
      nonceoffset: 39,
      pool_id: "pool",
      seed_hex: "00".repeat(32),
      target: "ffffffff",
      worker_id: "worker",
    };
    for (const {job, message} of [
      {job: {...baseJob, dev: "cpu*2", nonce: "ffffff00", thread_num: 1},
        message: /Initial RandomX worker nonce overflows/},
      {job: {...baseJob, dev: "cpu*16777216", nonce: "0", thread_num: 1},
        message: /Worker nonce step is too large/},
    ]) {
      let received = "";
      await new Promise((resolve, reject) => {
        const worker = new core.AsyncWorker(
          (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
            if (name !== "error") {
              reject(new Error("Expected RandomX validation error"));
              return;
            }
            if (typeof values.message !== "string") {
              reject(new Error("Native error omitted its message"));
              return;
            }
            received = values.message;
            clearTimeout(timeout);
            worker.sendToCpp("close");
          },
          () => {
            clearTimeout(timeout);
            resolve(undefined);
          },
          reject
        );
        const timeout = setTimeout(() => {
          worker.sendToCpp("close");
          reject(new Error("RandomX validation timed out"));
        }, 2500);
        worker.sendToCpp("job", job);
      });
      assert.match(received, message);
    }
  });

  // Cold dataset setup exceeded 13 seconds on hosted two-core runners. Bound the whole
  // result/resume sequence separately from the outer deadline's worker-shutdown grace.
  test("native RandomX labels its first result and resumes the same job", {timeout: 45000}, async () => {
    const job = {
      algo: "rx/0",
      blob_hex: "00".repeat(43),
      dev: "cpu",
      job_token: "token",
      nonce: "0",
      noncebytes: "4",
      nonceoffset: "39",
      pool_id: "pool",
      seed_hex: "00".repeat(32),
      target: "ffffffff",
      worker_id: "worker",
    };

    await new Promise((resolve, reject) => {
      let phase = "test";
      let closed = false;
      /** @type {string | undefined} */
      let expectedHash;
      const close = () => {
        if (closed) {return;}
        closed = true;
        worker.sendToCpp("close");
      };
      const worker = new core.AsyncWorker(
        (/** @type {string} */ name, /** @type {NativeValues} */ values) => {
          if (phase === "test" && name === "test") {
            expectedHash = values.result;
            phase = "first";
            worker.sendToCpp("job", {...job, job_id: "first"});
          } else if (phase === "first" && name === "result" && values.job_id === "first") {
            assert.equal(values.nonce, "00000000");
            assert.equal(values.hash, expectedHash);
            phase = "resumed";
            worker.sendToCpp("pause");
            worker.sendToCpp("job", {...job, job_id: "resumed"});
          } else if (phase === "resumed" && name === "result" && values.job_id === "resumed") {
            phase = "done";
            clearTimeout(timeout);
            close();
          } else if (name === "error") {
            const message = typeof values.message === "string"
              ? values.message : "Native error omitted its message";
            phase = "error";
            clearTimeout(timeout);
            close();
            reject(new Error(message));
          }
        },
        () => {
          clearTimeout(timeout);
          if (phase === "done") {
            resolve(undefined);
          } else {
            reject(new Error(`RandomX resume stopped in phase ${phase}`));
          }
        },
        reject
      );
      const timeout = setTimeout(() => {
        const timedOutPhase = phase;
        close();
        reject(new Error(`RandomX first-result/resume timed out in phase ${timedOutPhase}`));
      }, 30000);
      worker.sendToCpp("test", job);
    });
  });
});
