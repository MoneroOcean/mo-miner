"use strict";

const { assert, expectRun, fs, path, test } = require("./common/host-test");
const { runWorker: runCoreWorker } = require("./common/rest-worker");

test.describe("Native addon contracts", { concurrency: false }, () => {
  const root = path.join(__dirname, "..");
  // Source launches share the production resolver. Packages omit helper.js and their gate has
  // already selected MOM_NATIVE_PATH together with its runtime directory.
  const addonPath = fs.existsSync(path.join(root, "helper.js"))
    ? require("../helper").prepare_native_core_path()
    : process.env["MOM_NATIVE_PATH"] || path.join(root, "build",
      process.platform === "win32" ? "win" : "lin", "Release", "mom.node");
  const core = require(addonPath);
  const noop = () => undefined;

  const nonceRun = (first, step, count, bytes = 4) =>
    Array.from({ length: count }, (_, i) => (first + step * BigInt(i)).toString(16).padStart(bytes * 2, "0"));
  const ghostriderJob = (overrides = {}) => ({
    algo: "ghostrider", blob_hex: "00".repeat(80), dev: "cpu*8", job_id: "job", job_token: "token",
    noncebytes: 4, nonceoffset: 76, pool_id: "pool", target: "ffffffff", worker_id: "worker", ...overrides,
  });

  const rxJob = (overrides = {}) => ({
    algo: "rx/0", blob_hex: "00".repeat(43), dev: "cpu*2", job_id: "job", job_token: "token",
    noncebytes: 4, nonceoffset: 39, pool_id: "pool", seed_hex: "00".repeat(32), target: "ffffffff",
    worker_id: "worker", ...overrides,
  });
  const runNode = (script, { args = [], timeout = 5000, ...options } = {}) =>
    expectRun(process.execPath, [ ...args, "-e", `const core = require(${JSON.stringify(addonPath)});${script}` ], { timeout, ...options });
  const runWorker = (options) => runCoreWorker(core, options);
  const requireStringField = (values, field, eventName) => {
    if (typeof values[field] !== "string") { throw new Error(`Native ${eventName} omitted its ${field}`); }
    return values[field];
  };
  const requireTestResult = (values) => {
    if (typeof values.result !== "string" || values.result.length === 0) { throw new Error("Native test result was empty"); }
    return values.result;
  };
  async function firstNativeError(steps, options) {
    let message = "";
    await runWorker({ steps, ...options, onEvent(name, values, { close }) {
      if (options?.onlyError) { assert.equal(name, "error"); }
      if (name === "error") { message = requireStringField(values, "message", name); close(); }
    } });
    return message;
  }

  test.describe("Asynchronous callback exceptions", () => {
    for (const kind of [ "progress", "complete" ]) {
      const cmd = JSON.stringify(kind === "progress" ? "unknown-command" : "close");
      const cb = (done) => `${kind === "progress" ? "fail" : "() => undefined"},${kind === "complete" ? "fail" : done},fail`;
      for (const [ name, expr ] of [[ "Error", 'new Error("EXPECTED_CALLBACK_FAILURE")' ],
        [ "string", '"EXPECTED_CALLBACK_FAILURE"' ], [ "number", "42" ], [ "null", "null" ], [ "undefined", "undefined" ]]) {
        test(`${kind} callback propagates uncaught ${name} rather than swallowing it`, () => {
          const res = runNode(`const fail=()=>{throw ${expr};};new core.AsyncWorker(${cb("() => undefined")}).sendToCpp(${cmd});`, { status: 1 });
          assert.doesNotMatch(res.stderr, /DEP0168|Uncaught Node-API callback exception detected/);
        });
      }
      test(`${kind} callback honors a JS uncaughtException handler and permits clean close`, () => {
        const close = kind === "progress" ? 'w.sendToCpp("close");' : "";
        const res = runNode(`const e=new Error("EXPECTED_CALLBACK_FAILURE"),fail=()=>{throw e;};let w;process.once("uncaughtException",err=>{if(err!==e)throw new Error("Wrong");console.log("handled");${close}});w=new core.AsyncWorker(${cb('() => console.log("complete")')});w.sendToCpp(${cmd});`);
        assert.equal(res.stdout.trim(), kind === "progress" ? "handled\ncomplete" : "handled");
        assert.doesNotMatch(res.stderr, /DEP0168|Uncaught Node-API callback exception detected/);
      });
    }
  });

  test("native addon validates callbacks, argument types, exitNow, and command/job/CPU rejections", { timeout: 30000 }, async () => {
    assert.throws(() => new core.AsyncWorker(noop, noop), /requires progress, complete, and error callbacks/);
    assert.throws(() => new core.AsyncWorker(1, noop, noop), /callbacks must be functions/);
    assert.throws(() => core.exitNow("bad"), /code must be a number/);

    for (const value of [ undefined, null ]) { await runWorker({ steps: [[ "close", value ]]}); }
    await runWorker({ steps: [[ "close" ]]});
    await runWorker({ setup({ send, close }) {
      assert.throws(() => send(1, {}), /message name must be a string/);
      assert.throws(() => send("pause", 1), /values must be an object/);
      close();
    } });

    assert.match(await firstNativeError([[ "job", { job_id: "odd-target", job_token: "token", pool_id: "pool", target: "abc", worker_id: "worker" }]]), /Bad target hex/);
    assert.equal(await firstNativeError([[ "future_command" ]]), "Message processing exception: Unknown native command: future_command");

    const invalidBase = { job_id: "invalid", job_token: "token", pool_id: "pool", worker_id: "worker", thread_num: 1 };
    for (const [ command, values, error ] of [
      [ "test", { algo: "beamhash3", blob_hex: "00".repeat(44), dev: "gpu1", intensity: 2, noncebytes: 8, nonceoffset: 32 }, /Single-header solvers require intensity 1/ ],
      [ "test", { algo: "kawpow", blob_hex: "00".repeat(40), dev: "gpu1*2", noncebytes: 8, nonceoffset: 32 }, /GPU intensity must use the explicit job intensity field/ ],
      [ "test", { algo: "c29", blob_hex: "00".repeat(40), dev: "gpu1", intensity: 2 }, /Cycle solvers require batch size 1/ ],
      [ "test", { algo: "c30", blob_hex: "00".repeat(32), dev: "gpu1", intensity: 1, proofsize: 32 }, /c30 requires proof size 42/ ],
      [ "test", { algo: "ghostrider", blob_hex: "00".repeat(80), dev: "cpu*8", noncebytes: 4, nonceoffset: 77 }, /Nonce falls outside input blob/ ],
      [ "job", { ...invalidBase, algo: "ghostrider", blob_hex: "00".repeat(80), dev: "cpu*2", target: "ffffffff" }, /^Message processing exception: Bad CPU batch$/ ],
      [ "job", { ...invalidBase, algo: "pearlhash", target: "ffffffff", pearlhash_base_target: "zz" }, /Bad PearlHash base target hex/ ],
    ]) {
      assert.match(await firstNativeError([[ "pause" ], [ command, values ]]), error);
    }

    for (const algo of [ "hoohash", "etchash", "kawpow", "autolykos2", "cn/gpu", "c29" ]) {
      assert.match(await firstNativeError([[ "test", { algo, blob_hex: "00".repeat(80), dev: "cpu" }]]), /Unsupported algo/);
    }
  });

  test("native worker survives std::out_of_range, delivers progress before completion, and rejects posts after close", { timeout: 10000 }, async () => {
    const events = [];
    await runWorker({
      steps: [[ "test", { algo: "ghostrider", blob_hex: "00".repeat(80) }]],
      onEvent(name, values, { send, close }) {
        events.push(name === "error" ? "error:" + values.message : name);
        if (name === "error") { send("test", { algo: "ghostrider", blob_hex: "00".repeat(80), dev: "cpu*8" }); }
        if (name === "test") { close(); }
      },
    });
    assert.equal(events.length, 2, events.join(", "));
    assert.match(events[0] || "", /^error:Message processing exception: /);
    assert.equal(events[1], "test");

    const closeEvents = [];
    await runWorker({
      onEvent(name) { closeEvents.push(name); },
      setup({ send, close }) { send("job", {}); close(); assert.throws(() => send("pause"), /AsyncWorker is stopped/); },
    });
    assert.deepEqual(closeEvents, [ "error" ]);
  });

  for (const [ name, secondJob, delayMs, closeDelayMs, expectedError ] of [
    [ "native worker reports the replaced job's progress when the new job is rejected",
      ghostriderJob({ target: "01000000", job_id: "second", job_token: "second-token", nonce: "fffffffe", thread_id: 3, thread_num: 4 }),
      500, 0, /Initial worker nonce overflows/ ],
    [ "native worker keeps the current job when a new job fails early validation",
      rxJob({ blob_hex: "00".repeat(39) + "000000ab", job_id: "second", job_token: "second-token", nicehash_mask: "000000ff", nonce: "ffffff00", thread_num: 1 }),
      300, 200, /Initial RandomX worker nonce overflows/ ],
  ]) {
    test(name, { timeout: 10000 }, async () => {
      const events = [];
      await runWorker({
        steps: [[ "job", ghostriderJob({ target: "01000000", job_id: "first", job_token: "first-token", nonce: "0", thread_num: 1 }) ]],
        setup({ send }) { setTimeout(() => send("job", secondJob), delayMs); },
        onEvent(eventName, values, { close }) {
          events.push({ name: eventName, values });
          if (eventName === "error") { if (closeDelayMs) { setTimeout(close, closeDelayMs); } else { close(); } }
        },
      });
      const refusal = events.find((e) => e.name === "error")?.values;
      assert.match(refusal?.message || "", expectedError);
      assert.ok(refusal?.["job_rejected"] === "1" && refusal?.["job_token"] === "second-token");
      const lastNonces = events.filter((e) => e.name === "last_nonce").map((e) => e.values);
      assert.equal(lastNonces.length, 1, JSON.stringify(events));
      assert.ok(lastNonces[0]?.job_id === "first" && Number.parseInt(lastNonces[0]?.nonce || "0", 16) !== 0);
    });
  }

  test("native worker lifecycle neither hangs idle nor exits before completion, and joins GC-collected RandomX threads", () => {
    runNode("const noop=()=>undefined;new core.AsyncWorker(noop,noop,noop);");
    const started = runNode('new core.AsyncWorker(()=>undefined,()=>console.log("complete"),e=>{throw e;}).sendToCpp("close");');
    assert.equal(started.stdout.trim(), "complete");

    const gcRes = runNode('const ev=[];let w=new core.AsyncWorker(n=>{if(n!=="test")throw new Error(n);ev.push(n);w=null;global.gc();},' +
      '()=>{ev.push("complete");console.log(ev.join(","));},e=>{throw e;});' +
      `w.sendToCpp("test",{algo:"rx/0",blob_hex:"${"00".repeat(43)}",dev:"cpu",noncebytes:4,nonceoffset:39,seed_hex:"${"00".repeat(32)}"});`,
    { args: [ "--expose-gc" ], timeout: 15000 });
    assert.equal(gcRes.stdout.trim(), "test,complete");
  });

  test("native worker leaves SYCL options unset and sizes panthera RandomX memory", {
    skip: process.platform === "linux" ? false : "reads Linux /proc virtual memory", timeout: 60000,
  }, () => {
    const res = runNode('const fs=require("node:fs"),vm=()=>Number(/^VmSize:\\s+(\\d+) kB$/m.exec(fs.readFileSync("/proc/self/status","utf8"))[1]),b=vm();' +
      'const w=new core.AsyncWorker((n,v)=>{if(n==="error")throw new Error(v.message);if(n==="test"){console.log(vm()-b,"SYCL_PROGRAM_COMPILE_OPTIONS" in process.env);w.sendToCpp("close");}},()=>undefined,e=>{throw e;});' +
      `w.sendToCpp("test",{algo:"panthera",blob_hex:"${"00".repeat(43)}",dev:"cpu",noncebytes:4,nonceoffset:39,seed_hex:"${"00".repeat(32)}"});`,
    { timeout: 55000, env: { ...process.env, SYCL_PROGRAM_COMPILE_OPTIONS: undefined }});
    const [ grown, optionsSet ] = res.stdout.trim().split(" "), grownKiB = Number(grown);
    assert.ok(grownKiB > 0 && grownKiB < 1024 * 1024, `VmSize grew by ${grown} KiB`);
    assert.equal(optionsSet, "false");
  });

  test("native worker rejects unavailable CPU batches and remains retryable", { timeout: 10000 }, () => {
    const job = {
      algo: "ghostrider", dev: "cpu*8", noncebytes: 4, nonceoffset: 76,
      blob_hex: "000000208c246d0b90c3b389c4086e8b672ee040d64db5b9648527133e217fbfa48da64c0f3c0a0b0e8350800568b40fbb323ac3ccdf2965de51b9aaeb939b4f11ff81c49b74a16156ff251c00000000",
    };
    const expected = Array(8).fill("84402e62b6bedafcd65f6ba13b59ff19ad7f273900c59fa49bfbb5f67e10030f").join(" ");
    const res = runNode(`const assert=require("node:assert/strict"),job=${JSON.stringify(job)},ev=[];let p="unsupported";` +
      'const w=new core.AsyncWorker((n,v)=>{if(n==="error"){assert.equal(p,"unsupported");assert.equal(v.message,"Message processing exception: Bad CPU batch");ev.push("error");p="valid";w.sendToCpp("test",job);}' +
      `else{assert.equal(n,"test");assert.equal(p,"valid");assert.equal(v.result,${JSON.stringify(expected)});ev.push("test");p="done";w.sendToCpp("close");}},` +
      '()=>{clearTimeout(dl);assert.equal(p,"done");ev.push("complete");console.log(JSON.stringify(ev));},e=>{throw e;});' +
      'const dl=setTimeout(()=>w.sendToCpp("close"),5000);w.sendToCpp("test",{...job,dev:"cpu*2"});', { timeout: 8000 });
    assert.deepEqual(JSON.parse(res.stdout), [ "error", "test", "complete" ]);
  });

  async function checkFinalBatch(job, nonces, afterBenchmark = false) {
    const results = [], errors = [];
    await runWorker({
      steps: afterBenchmark ? [[ "bench", job ], [ "job", job ]] : [[ "job", job ]],
      timeoutMs: 1000, timeoutMessage: "Final nonce batch timed out",
      onEvent(name, values, { close }) {
        if (name === "result") {
          results.push(requireStringField(values, "nonce", name));
          if (results.length > nonces.length) { close(); }
        } else if (name === "error") { errors.push(requireStringField(values, "message", name)); close(); }
      },
      onComplete() { assert.deepEqual(errors, [ "Nonce overflow" ]); },
    });
    assert.deepEqual(results, nonces);
  }

  test("native mining resets benchmark state and protected-prefix GhostRider batches reach overflow", { timeout: 15000 }, async () => {
    await checkFinalBatch(ghostriderJob({ job_id: "final-batch", nonce: "fffffff8", noncebytes: "4", nonceoffset: "76" }),
      nonceRun(0xfffffff8n, 1n, 8), true);
    for (const [ noncebytes, nonces ] of [[ 4, nonceRun(0xabfffff8n, 1n, 8) ], [ 8, nonceRun(0xabfffffffffffff8n, 1n, 8, 8) ]]) {
      await checkFinalBatch(ghostriderJob({
        job_id: `protected-prefix-${noncebytes}`, nicehash_mask: "ff" + "00".repeat(noncebytes - 1),
        nonce: nonces[0], noncebytes, nonceoffset: String(80 - noncebytes),
      }), nonces);
    }
  });

  for (const [ algo, intervalMs, deadlineMs, timeoutMs, newHeight ] of [
    [ "ghostrider", 5000, 14000, 20000, false ],
    [ "ghostrider", 5000, 14000, 20000, true ],
    [ "panthera", 2000, 30000, 40000, false ],
  ]) {
    test(`native benchmark keeps hashrate window across changed input ${algo}${newHeight ? " and height" : ""}`, { timeout: timeoutMs }, async () => {
      const gr = algo === "ghostrider", blobBytes = gr ? 80 : 43;
      const job = { algo, blob_hex: "00".repeat(blobBytes), dev: gr ? "cpu*8" : "cpu*2", nonce: "0", noncebytes: 4,
        nonceoffset: gr ? 76 : 39, ...(gr ? {} : { seed_hex: "00".repeat(32) }) };
      let hashrate, timer, seq = 0;
      try {
        await runWorker({
          steps: [[ "bench", job ]], timeoutMs: deadlineMs, timeoutMessage: "Native benchmark hashrate timed out",
          setup({ send }) {
            timer = setInterval(() => {
              if (gr) { clearInterval(timer); }
              seq = seq % 255 + 1;
              send("bench", { ...job, blob_hex: seq.toString(16).padStart(2, "0").repeat(blobBytes), ...(newHeight ? { height: seq } : {}) });
            }, intervalMs);
          },
          onEvent(name, values, { close, fail }) {
            if (name === "hashrate") {
              const rate = Number(values["hashrate"]);
              if (Number.isFinite(rate) && rate > 0) { hashrate = rate; close(); }
            } else if (name === "error") {
              fail(new Error(typeof values.message === "string" ? values.message : "Native error omitted its message"));
            }
          },
          onComplete() { if (hashrate === undefined) { throw new Error("Native benchmark closed before reporting hashrate"); } },
        });
      } finally { clearInterval(timer); }
      assert.ok(Number.isFinite(hashrate) && hashrate > 0);
    });
  }

  test("native allocation failures leave CPU jobs retryable", { timeout: 15000 }, async () => {
    const expectedError = "Message processing exception: Requested allocation is too large";
    for (const retry of [ false, true ]) {
      const results = [], errors = [];
      const cpuJob = ghostriderJob({ job_id: "allocation-recovery", nonce: "fffffff8", noncebytes: "4", nonceoffset: "76" });
      const gpuJob = { ...cpuJob, algo: "cn/gpu", blob_hex: "00".repeat(44), dev: "gpu1", intensity: 16777216, nonceoffset: "39" };
      let phase = "cpu";
      await runWorker({
        steps: [[ "test", cpuJob ]], timeoutMs: 5000, timeoutMessage: () => `Native allocation recovery timed out during ${phase}`,
        onEvent(name, values, { send, close }) {
          if (name === "test") {
            results.push(requireTestResult(values));
            if (phase === "cpu") { phase = "gpu"; send(retry ? "test" : "job", gpuJob); } else { assert.equal(phase, "retry"); phase = "done"; close(); }
          } else if (name === "error") {
            assert.ok(phase === "gpu" && values.message === expectedError && values["device_failed"] === "1");
            assert.ok(values["job_rejected"] === undefined && values["job_token"] === undefined);
            errors.push(values.message);
            if (retry) { phase = "retry"; send("test", cpuJob); } else { phase = "done"; close(); }
          } else { throw new Error("Unexpected native event: " + name); }
        },
        onComplete() { if (phase !== "done") { throw new Error("Native allocation recovery completed during " + phase); } },
      });
      assert.deepEqual(errors, [ expectedError ]);
      assert.ok(results.length === (retry ? 2 : 1) && results[0] && (!retry || results[0] === results[1]));
    }
  });

  async function checkTrailingSlot({ job, nonces, expectedLastNonce, hashJob, timeoutMs, timeoutMessage }) {
    const results = [], errors = [];
    let lastNonce, expectedHash, phase = hashJob ? "hash" : "mining";
    await runWorker({
      steps: hashJob ? [[ "test", hashJob ]] : [[ "job", job ]], timeoutMs, timeoutMessage,
      onEvent(name, values, { close, isClosed, send }) {
        if (phase === "hash" && name === "test") {
          expectedHash = requireTestResult(values).split(" ")[0] || "";
          phase = "mining"; send("job", job);
        } else if (phase === "mining" && name === "result") {
          const nonce = requireStringField(values, "nonce", name);
          if (hashJob && nonce === nonces[0] && values.hash !== expectedHash) { throw new Error("Native result hash mismatch"); }
          results.push(nonce);
        } else if (phase === "mining" && name === "error") {
          const msg = requireStringField(values, "message", name);
          errors.push(msg); if (msg === "Nonce overflow") { close(); }
        } else if (isClosed() && name === "last_nonce") {
          assert.ok(lastNonce === undefined && requireStringField(values, "nonce", name) === expectedLastNonce);
          for (const key of [ "pool_id", "job_id", "job_token" ]) { if (values[key] !== undefined) { assert.equal(values[key], job[key]); } }
          lastNonce = values.nonce;
        } else { throw new Error("Unexpected native event: " + name); }
      },
    });
    assert.deepEqual(results, nonces);
    assert.deepEqual(errors, [ "Nonce overflow" ]);
    assert.equal(lastNonce, expectedLastNonce);
  }

  test("native NiceHash four-byte lanes preserve trailing nonce slots and ignore stale supplied slots", { timeout: 15000 }, async () => {
    for (const [ thread_id, nonces ] of [[ 0, nonceRun(0xfffff0abn, 0x200n, 8) ], [ 1, nonceRun(0xfffff1abn, 0x200n, 8) ]]) {
      await checkTrailingSlot({
        job: ghostriderJob({ blob_hex: "00".repeat(76) + "000000ab", job_id: `trailing-slot-${thread_id}`,
          nicehash_mask: "000000ff", nonce: "fffff000", thread_id, thread_num: 2 }),
        nonces, expectedLastNonce: nonces.at(-1),
        hashJob: { algo: "ghostrider", blob_hex: "00".repeat(76) + nonces[0], dev: "cpu*8", noncebytes: 4, nonceoffset: 76 },
        timeoutMs: 5000, timeoutMessage: `Trailing-slot worker ${thread_id} timed out`,
      });
    }
    await checkTrailingSlot({
      job: ghostriderJob({ blob_hex: "00".repeat(76) + "000000ab", job_id: "trailing-slot-stale", nicehash_mask: "000000ff", nonce: "fffff8cd" }),
      nonces: nonceRun(0xfffff8abn, 0x100n, 8), expectedLastNonce: "ffffffab", timeoutMs: 2500, timeoutMessage: "Stale-slot worker timed out",
    });
  });

  for (const [ name, label, job, nonces, last ] of [
    [ "native RandomX trailing nonce slots finish two counters", "trailing-slot",
      rxJob({ blob_hex: "00".repeat(39) + "000000ab", job_id: "rx-trailing-slot", nicehash_mask: "000000ff", nonce: "fffff800", thread_id: 0, thread_num: 2 }),
      [ "fffff8ab", "fffff9ab", "fffffcab", "fffffdab" ], [ "fffffcab", "fffffdab" ]],
    [ "native RandomX threads search their worker's slice of each round", "slice",
      rxJob({ job_id: "rx-slice", nonce: "fffffff0", thread_id: 1, thread_num: 2, batch_offset: 3, batch_stride: 5 }),
      [ "fffffff3", "fffffff4", "fffffff8", "fffffff9", "fffffffd", "fffffffe" ], [ "fffffffd", "fffffffe" ]],
  ]) {
    test(name, { timeout: 30000 }, async () => {
      const results = [], lastNonces = [], errors = [];
      await runWorker({
        steps: [[ "job", job ]], timeoutMs: 20000, timeoutMessage: `RandomX ${label} worker timed out`,
        onEvent(event, values, { close }) {
          if (event === "result" || event === "last_nonce") {
            (event === "result" ? results : lastNonces).push(requireStringField(values, "nonce", event));
          } else if (event === "error" && values.message === "Nonce overflow") {
            errors.push(values.message);
          } else { throw new Error("Unexpected native event: " + event + " " + JSON.stringify(values)); }
          if (results.length === nonces.length && errors.length === 1 && lastNonces.length === last.length) { close(); }
        },
      });
      assert.deepEqual(results.sort(), nonces);
      assert.deepEqual(lastNonces.sort(), last);
      assert.deepEqual(errors, [ "Nonce overflow" ]);
    });
  }

  test("native RandomX rejects scaled initial and step overflow", { timeout: 5000 }, async () => {
    const baseJob = rxJob({ blob_hex: "00".repeat(39) + "000000ab", job_id: "rx-invalid-range", nicehash_mask: "000000ff" });
    for (const [ overrides, pattern ] of [
      [{ dev: "cpu*2", nonce: "ffffff00", thread_num: 1 }, /Initial RandomX worker nonce overflows/ ],
      [{ dev: "cpu*16777216", nonce: "0", thread_num: 1 }, /Worker nonce step is too large/ ],
      [{ dev: "cpu*2", nonce: "0", thread_num: 2, batch_offset: 2, batch_stride: 3 }, /Invalid worker batch slice/ ],
    ]) {
      assert.match(await firstNativeError([[ "job", { ...baseJob, ...overrides }]],
        { onlyError: true, timeoutMs: 2500, timeoutMessage: "RandomX validation timed out" }), pattern);
    }
  });

  test("native RandomX labels its first result and resumes the same job", { timeout: 45000 }, async () => {
    const job = rxJob({ dev: "cpu", nonce: "0", noncebytes: "4", nonceoffset: "39" });
    delete job.job_id;
    let phase = "test", expectedHash;
    await runWorker({
      steps: [[ "test", job ]],
      timeoutMs: 30000,
      timeoutMessage: () => `RandomX first-result/resume timed out in phase ${phase}`,
      onEvent(name, values, { send, close }) {
        if (phase === "test" && name === "test") {
          expectedHash = values.result;
          phase = "first";
          send("job", { ...job, job_id: phase });
        } else if (phase === "first" && name === "result" && values.job_id === "first") {
          assert.equal(values.nonce, "00000000");
          assert.equal(values.hash, expectedHash);
          phase = "resumed";
          send("pause");
          send("job", { ...job, job_id: phase });
        } else if (phase === "resumed" && name === "result" && values.job_id === "resumed") {
          phase = "done";
          close();
        } else if (name === "error") {
          throw new Error(requireStringField(values, "message", name));
        }
      },
      onComplete() { assert.equal(phase, "done", `RandomX resume stopped in phase ${phase}`); },
    });
  });
});
