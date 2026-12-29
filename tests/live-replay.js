"use strict";

const { test, assert, fs, path, spawnSync, assertProperties, assertRows, tempDir } = require("./common/host-test");
const { exponentialCadence, parseCadence, replayPool, parseArgs } = require("./tools/live-replay");
const { jobOf } = require("./tools/record-jobs");

test.describe("Live-yield replay pool", () => {
  test("a seeded exponential cadence repeats exactly and has the requested mean", () => {
    const a = exponentialCadence(2, 7, 20000), b = exponentialCadence(2, 7, 20000);
    assert.deepEqual(a, b);
    assert.notDeepEqual(exponentialCadence(2, 8, 10), a.slice(0, 10));
    const mean = a.reduce((sum, step) => sum + step.seconds, 0) / a.length;
    assert.ok(Math.abs(mean - 2) < 0.05, `mean ${mean}`);
    assert.ok(a.every((step) => step.newBlock && step.seconds > 0));
  });

  test("a recorded cadence keeps its same-block refreshes and rejects malformed lines", () => {
    assert.deepEqual(parseCadence("# recorded\n0.5\t1\n0.25 0\n\n"), [{ seconds: 0.5, newBlock: true }, { seconds: 0.25, newBlock: false }]);
    assert.throws(() => parseCadence("1\t2\n"), /Bad cadence line/);
    assert.throws(() => parseCadence("-1\t1\n"), /Bad cadence line/);
    assert.throws(() => parseCadence("# nothing\n"), /Empty cadence/);
  });

  test("a dialect with heights keeps the block's earlier jobs until the next block", () => {
    const pool = replayPool("octopus", 2 ** 24);
    const first = pool.next(true), refresh = pool.next(false);
    assert.equal(first.height, refresh.height);
    assert.ok(pool.accepts(first.job_id) && pool.accepts(refresh.job_id));
    const next = pool.next(true);
    assert.equal(next.height, (first.height ?? 0) + 1);
    assert.ok(!pool.accepts(first.job_id) && !pool.accepts(refresh.job_id) && pool.accepts(next.job_id));
  });

  test("a dialect without heights accepts only the current job, even after a same-block refresh", () => {
    for (const algo of [ "xelishashv3", "walahash", "etchash" ]) {
      const pool = replayPool(algo, 2 ** 24);
      const first = pool.next(true), refresh = pool.next(false);
      assert.ok(!pool.accepts(first.job_id) && pool.accepts(refresh.job_id), algo);
      // Etchash needs a height for its DAG epoch; it changes with every job so MoM never keeps an earlier one.
      if (algo === "etchash") { assert.notEqual(first.height, refresh.height); } else { assert.equal(first.height, undefined); }
    }
  });

  test("jobs have the header layout MoM expects and a target for the requested work", () => {
    const sizes = { octopus: 32, etchash: 32, xelishashv3: 112, walahash: 80 };
    for (const [ algo, bytes ] of Object.entries(sizes)) {
      const pool = replayPool(algo, 2 ** 20), job = pool.next(true);
      assert.match(job.blob, new RegExp(`^[0-9a-f]{${2 * bytes}}$`), algo);
      assert.equal(BigInt("0x" + job.target), (1n << 236n) - 1n);
    }
    // Each job has its own header, and a second replay gets the same ones, so two builds' shares can be compared.
    const first = replayPool("walahash", 1), second = replayPool("walahash", 1);
    const one = first.next(true), two = first.next(true);
    assert.notEqual(one.blob.slice(0, 64), two.blob.slice(0, 64));
    assert.deepEqual([ second.next(true), second.next(true) ], [ one, two ]);
  });

  test("arguments need a known algorithm and positive numbers", () => {
    assert.equal(parseArgs([ "octopus", "out", "--seconds", "30" ]).seconds, 30);
    assert.throws(() => parseArgs([ "rx/0", "out" ]), /usage/);
    assert.throws(() => parseArgs([ "octopus", "out", "--work", "0" ]), /Bad --work/);
    assert.throws(() => parseArgs([ "octopus", "out", "--seconds" ]), /Bad argument/);
  });

  test("the recorder marks new blocks by height, seed or clean flag", () => {
    const last = { height: 7, seed: "aa" };
    assert.equal(jobOf("conflux", { method: "mining.notify", params: [ "j", 7, "h", "0x1" ]}, last)?.newBlock, false);
    assert.equal(jobOf("conflux", { method: "mining.notify", params: [ "j", 8, "h", "0x1" ]}, last)?.newBlock, true);
    assert.equal(jobOf("eth", { method: "mining.notify", params: [ "j", "aa", "h", false ]}, last)?.newBlock, false);
    assert.equal(jobOf("eth", { method: "mining.notify", params: [ "j", "bb", "h", false ]}, last)?.newBlock, true);
    assert.equal(jobOf("xelis", { method: "mining.notify", params: [ "j", "t", "h", "xel/v3", false ]}, last)?.newBlock, false);
    // MoneroOcean forwards Etchash in the eth form on a login connection.
    assert.equal(jobOf("login", { method: "mining.notify", algo: "etchash", params: [ "j", "aa", "h", true ]}, last)?.newBlock, true);
    assert.equal(jobOf("login", { method: "job", params: { job_id: "j", height: 7 }}, last)?.newBlock, false);
    assert.equal(jobOf("kaspa", { method: "mining.set_difficulty", params: [ 1 ]}, last), null);
  });

  test("the recorded live cadences parse", () => {
    const dir = path.join(__dirname, "fixtures", "live-cadence");
    assertRows(fs.readdirSync(dir), (name) =>
      assert.ok(parseCadence(fs.readFileSync(path.join(dir, name), "utf8")).length > 10, name));
  });

  // A stand-in miner logs in, then either never submits (and exits on "close", as MoM does) or sends a malformed line
  // and ignores "close". It records its pid and ends itself after 30 s, so a failing run leaves nothing behind.
  const fakeMiner = `"use strict";
const fs = require("node:fs"), net = require("node:net");
const config = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
fs.writeFileSync(process.env.FAKE_PID_FILE, String(process.pid));
setTimeout(() => process.exit(0), 30000);
const socket = net.connect(config.pools[0].port, "127.0.0.1", () => {
  socket.write(JSON.stringify({ id: 1, method: "login", params: {} }) + "\\n");
  if (process.env.FAKE_MODE === "garbage") { socket.write("not json\\n"); }
});
socket.on("error", () => undefined);
if (process.env.FAKE_MODE === "silent") {
  socket.on("close", () => process.exit(0));
  process.stdin.on("data", (bytes) => { if (String(bytes).includes("close")) { process.exit(0); } });
} else { process.stdin.resume(); }
`;

  function runWithFakeMiner(t, mode) {
    const root = tempDir(t, "mom-live-replay-");
    const miner = path.join(root, "fake-miner.js"), pidFile = path.join(root, "miner.pid"), out = path.join(root, "out");
    fs.writeFileSync(miner, fakeMiner);
    const started = Date.now();
    const run = spawnSync(process.execPath, [ path.join(__dirname, "tools", "live-replay.js"), "walahash", out, "--dev", "gpu1",
      "--miner", miner, "--seconds", "1", "--warmup", "1", "--startup", "2" ],
    { encoding: "utf8", timeout: 20000, env: { ...process.env, FAKE_MODE: mode, FAKE_PID_FILE: pidFile }});
    const pid = Number(fs.readFileSync(pidFile, "utf8"));
    let alive = true;
    try { process.kill(pid, 0); } catch { alive = false; }
    if (alive) { process.kill(pid, "SIGKILL"); }
    return { run, alive, seconds: (Date.now() - started) / 1000, out };
  }

  test("a miner that never submits ends at the startup, warmup and window deadline", (t) => {
    const { run, alive, seconds, out } = runWithFakeMiner(t, "silent");
    assert.equal(run.status, 1, run.stderr);
    assert.ok(seconds < 15, `ran ${seconds} s`);
    assert.ok(!alive);
    const summary = JSON.parse(fs.readFileSync(path.join(out, "summary.json"), "utf8"));
    assertProperties(summary, { complete: false, timed_out: true });
  });

  test("a malformed line from the miner ends the run and its process group", (t) => {
    const { run, alive, out } = runWithFakeMiner(t, "garbage");
    assert.equal(run.status, 1, run.stderr);
    assert.ok(!alive, "the miner still runs");
    const summary = JSON.parse(fs.readFileSync(path.join(out, "summary.json"), "utf8"));
    assert.equal(summary.complete, false);
    assert.match(summary.error, /Malformed line/);
  });
});
