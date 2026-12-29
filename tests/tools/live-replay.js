"use strict";

// Live-yield replay: runs the real `mom.js mine` against a private loopback pool that pushes jobs on a recorded (or
// seeded exponential) cadence and counts the shares a real pool would still accept. The benchmark cannot see the work a
// job change throws away; this does. It speaks the MoneroOcean login dialect for every algorithm and mirrors each
// coin's own dialect only where that matters, in what MoM may submit: a job carries a height (and so lets MoM keep
// earlier jobs of its block) only for dialects that send one. Shares are not rehashed; the vectors cover correctness.
//
//   node tests/tools/live-replay.js <algo> <output dir> [--seconds 300] [--warmup 60] [--work HASHES]
//     [--cadence FILE | --interval SECONDS] [--seed N] [--dev DEVICES] [--startup 900] [--miner FILE]
//
// A cadence file has one line per job, `<seconds since the previous job>\t<1 new block | 0 same-block refresh>`; it is
// replayed in a loop. A run that has no share within --startup seconds (DAG build and kernel JIT) ends unfinished at
// startup + warmup + seconds, and so does one whose miner sends a malformed line. --miner runs FILE instead of mom.js
// (tests). Results: summary.json, jobs.tsv, shares.tsv and miner.log in the output directory.
const fs = require("node:fs");
const path = require("node:path");
const net = require("node:net");
const crypto = require("node:crypto");
const { spawn, spawnSync } = require("node:child_process");
const { once } = require("node:events");
const repo = path.resolve(__dirname, "../..");


// Per algorithm: the start height (inside one DAG epoch for the whole run, so a job change never rebuilds a DAG), whether
// the coin's dialect sends a height, and the job blob around a fresh 32-byte header.
const ALGOS = {
  // Conflux notify carries the height; 163140572 is MoM's bench epoch 311 with 437k heights to spare.
  octopus: { height: 163140572, heightInDialect: true, blob: (header) => header },
  // EthereumStratum sends a seed, no height: every job is its own block. Heights 24660000-24689999 are seed epoch 822.
  etchash: { height: 24661000, heightInDialect: false, blob: (header) => header },
  // XELIS: work hash, timestamp, nonce, then the subscribe's extranonce and public key (fixed per run).
  xelishashv3: { heightInDialect: false, blob: (header, fixed) => header + "00000193f0a1b2c3" + "00".repeat(8) + fixed + fixed },
  // Kaspa family: pre-pow hash, timestamp, 32 zero bytes, nonce.
  walahash: { heightInDialect: false, blob: (header) => header + "52c9f84301000000" + "00".repeat(40) },
  karlsenhashv2: { heightInDialect: false, blob: (header) => header + "52c9f84301000000" + "00".repeat(40) },
};

/** Deterministic exponential cadence, the same for every arm of one seed. */
function exponentialCadence(mean, seed, count) {
  let state = seed >>> 0;
  const steps = [];
  for (let i = 0; i < count; ++i) {
    // mulberry32
    state = (state + 0x6D2B79F5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    const u = (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
    steps.push({ seconds: -mean * Math.log(u), newBlock: true });
  }
  return steps;
}

function parseCadence(text) {
  const steps = [];
  for (const raw of text.split("\n")) {
    const line = raw.replace(/#.*/, "").trim();
    if (!line) { continue; }
    const [ seconds, block ] = line.split(/\s+/);
    const value = Number(seconds);
    if (!Number.isFinite(value) || value < 0 || (block !== "0" && block !== "1")) { throw new Error(`Bad cadence line: ${raw}`); }
    steps.push({ seconds: value, newBlock: block === "1" });
  }
  if (!steps.length || steps.every((step) => step.seconds === 0)) { throw new Error("Empty cadence"); }
  return steps;
}

/** The pool side: jobs on the cadence, shares judged as a pool that keeps only the current block's jobs would. */
function replayPool(algo, work) {
  const spec = ALGOS[algo];
  if (!spec) { throw new Error(`No replay layout for ${algo}`); }
  const target = (((1n << 256n) / BigInt(work)) - 1n).toString(16).padStart(64, "0");
  // Headers follow from the job number, so two builds replayed on one cadence get the same jobs (compare their shares).
  const digest = (text) => crypto.createHash("sha256").update(`${algo}:${text}`).digest("hex");
  const fixed = digest("fixed");
  let serial = 0, block = 0;
  let blockJobs = new Set();
  return {
    target,
    next(newBlock) {
      // Without a height in its dialect, a coin's job is never kept by MoM, so treat each as a new block.
      if (newBlock || !spec.heightInDialect || serial === 0) { ++block; blockJobs = new Set(); }
      const job = { algo, job_id: `r${++serial}`, blob: spec.blob(digest(String(serial)), fixed), target };
      blockJobs.add(job.job_id);
      return spec.height === undefined ? job : { ...job, height: spec.height + block };
    },
    accepts(jobId) { return blockJobs.has(jobId); },
  };
}

function parseArgs(argv) {
  const [ algo, out, ...rest ] = argv;
  const named = {};
  for (let i = 0; i < rest.length; i += 2) {
    const key = rest[i], value = rest[i + 1];
    if (!key?.startsWith("--") || value === undefined) { throw new Error(`Bad argument ${key}`); }
    named[key.slice(2)] = value;
  }
  if (!algo || !out || !ALGOS[algo]) { throw new Error("usage: live-replay.js <algo> <output dir> [options]; see the file header"); }
  const number = (key, fallback) => {
    const value = Number(named[key] ?? fallback);
    if (!Number.isFinite(value) || value <= 0) { throw new Error(`Bad --${key}`); }
    return value;
  };
  return { algo, out: path.resolve(out), seconds: number("seconds", 300), warmup: number("warmup", 60),
    work: number("work", 2 ** 24), seed: number("seed", 1), interval: number("interval", 1), startup: number("startup", 900),
    cadence: named["cadence"], dev: named["dev"], miner: path.resolve(named["miner"] ?? path.join(repo, "mom.js")) };
}

/** The device string `mom algos` offers for the algorithm, without its backend suffix (as ops/measure.py does). */
function discoverDevice(algo) {
  const run = spawnSync(process.execPath, [ path.join(repo, "mom.js"), "algos" ], { encoding: "utf8", timeout: 900000 });
  const match = /MOM_ALGORITHMS\s+(\{[^\r\n]+\})/.exec(run.stdout || "");
  const value = match?.[1] ? JSON.parse(match[1])[algo] : undefined;
  if (typeof value !== "string") { throw new Error(`mom algos does not offer ${algo}: ${run.stderr}`); }
  return value.replace(/:(auto\[[^\]]+\]|[a-z0-9_-]+)$/, "");
}

async function replay(args) {
  fs.mkdirSync(args.out, { recursive: true });
  const steps = args.cadence ? parseCadence(fs.readFileSync(args.cadence, "utf8")) : exponentialCadence(args.interval, args.seed, 100000);
  const dev = args.dev || discoverDevice(args.algo);
  const pool = replayPool(args.algo, args.work);
  const jobsLog = fs.createWriteStream(path.join(args.out, "jobs.tsv"));
  const sharesLog = fs.createWriteStream(path.join(args.out, "shares.tsv"));
  jobsLog.write("time\tjob_id\theight\tnew_block\n"); sharesLog.write("time\tjob_id\tverdict\tin_window\tnonce\tresult\n");
  const t0 = Date.now(), now = () => (Date.now() - t0) / 1000;
  let windowStart = null;
  let accepted = 0, stale = 0, outside = 0, jobs = 0, stopping = false, closed = false, timedOut = false;
  let error = null;
  const rates = [];
  let client = null;
  let timer;
  const send = (value) => { if (client && !client.destroyed) { client.write(JSON.stringify(value) + "\n"); } };
  const push = (newBlock) => {
    const job = pool.next(newBlock);
    ++jobs;
    jobsLog.write(`${now().toFixed(3)}\t${job.job_id}\t${job.height ?? ""}\t${newBlock ? 1 : 0}\n`);
    return job;
  };
  let step = 0;
  const schedule = () => {
    const next = steps[step++ % steps.length];
    if (!next) { return; }
    timer = setTimeout(() => { send({ jsonrpc: "2.0", method: "job", params: push(next.newBlock) }); schedule(); }, next.seconds * 1000);
  };
  const server = net.createServer((socket) => {
    if (client) { socket.destroy(); return; }
    client = socket;
    socket.on("error", () => undefined);
    let input = "";
    socket.on("data", (bytes) => {
      input += bytes.toString("utf8");
      let end;
      while ((end = input.indexOf("\n")) !== -1) {
        const line = input.slice(0, end); input = input.slice(end + 1);
        let message;
        try { message = JSON.parse(line); } catch {
          error ??= `Malformed line from the miner: ${line.slice(0, 200)}`;
          input = ""; socket.destroy(); killMiner(); return;
        }
        if (message.method === "login") {
          send({ id: message.id, jsonrpc: "2.0", error: null,
            result: { id: "replay", status: "OK", extensions: [ "mo-native" ], job: push(true) }});
          schedule();
        } else if (message.method === "submit") {
          // The window opens a warmup after the first share (DAG build and kernel JIT are done by then). Mining mode
          // reports a rate only after a minute without a job change, so the rate cannot open it.
          if (windowStart === null) {
            windowStart = now() + args.warmup;
            setTimeout(stop, (args.warmup + args.seconds) * 1000);
          }
          const jobId = String(message.params?.job_id), ok = pool.accepts(jobId);
          const inWindow = windowStart !== null && now() >= windowStart && now() < windowStart + args.seconds;
          if (!inWindow) { ++outside; } else if (ok) { ++accepted; } else { ++stale; }
          // Nonce and result let two builds' shares for the same job be compared.
          sharesLog.write(`${now().toFixed(3)}\t${jobId}\t${ok ? "accepted" : "stale"}\t${inWindow ? 1 : 0}\t` +
                          `${message.params?.nonce}\t${message.params?.result}\n`);
          send(ok ? { id: message.id, jsonrpc: "2.0", error: null, result: { status: "OK" }}
            : { id: message.id, jsonrpc: "2.0", error: { code: -1, message: "Stale share" }, result: null });
        } else if (message.method !== "keepalived") {
          send({ id: message.id, jsonrpc: "2.0", error: { code: -1, message: "Unsupported method" }, result: null });
        }
      }
    });
  });
  server.listen({ host: "127.0.0.1", port: 0 }); await once(server, "listening");
  const address = server.address();
  if (!address || typeof address === "string") { throw new Error("No loopback pool"); }
  const config = path.join(args.out, "config.json");
  fs.writeFileSync(config, JSON.stringify({ bench_algo_params: 0, log_level: 0, save_config: path.join(args.out, "saved.json"),
    pools: [{ url: "127.0.0.1", port: address.port, login: "replay", protocol: "login", use_subscribe: false, is_keepalive: false }],
    pool_ids: { primary: 0, donate: null }, pool_time: { connect_throttle: 0.05, first_job_wait: 3, close_wait: 0.01 },
    algo_params: { [args.algo]: { dev, perf: 1 }}}));
  const miner = spawn(process.execPath, [ args.miner, "mine", config ], { cwd: repo, detached: true,
    env: { ...process.env, MOM_BENCHMARK_CONTROL_STDIN: "1", MOM_TEST_NO_POOL_NETWORK: "1", MOM_SKIP_MSR: "1" }});
  const log = fs.createWriteStream(path.join(args.out, "miner.log"));
  const rateLine = new RegExp(`Algo ${args.algo} \\([^)]*\\) hashrate: ([0-9.]+) ([KMGT]?)H/s`);
  // The miner leads its own process group (detached), which holds its workers too. Signal it only while it runs: once
  // the group is gone its id may be reused. Windows has no process groups (a negative pid is refused): end the miner's
  // process tree there instead.
  const killMiner = () => {
    if (closed || !miner.pid) { return; }
    if (process.platform === "win32") {
      spawnSync("taskkill", [ "/T", "/F", "/PID", String(miner.pid) ], { stdio: "ignore", windowsHide: true });
      return;
    }
    try { process.kill(-miner.pid, "SIGKILL"); } catch { /* already gone */ }
  };
  process.on("exit", killMiner);
  const stop = () => {
    if (stopping) { return; }
    stopping = true; clearTimeout(timer); miner.stdin.write("close\n");
    setTimeout(killMiner, 120000).unref();
  };
  const deadline = setTimeout(() => { timedOut = true; stop(); }, (args.startup + args.warmup + args.seconds) * 1000);
  let pending = "";
  const onOutput = (bytes) => {
    log.write(bytes); pending += bytes.toString("utf8");
    let end;
    while ((end = pending.indexOf("\n")) !== -1) {
      const line = pending.slice(0, end); pending = pending.slice(end + 1);
      const m = rateLine.exec(line);
      if (!m) { continue; }
      const rate = Number(m[1]) * 1000 ** " KMGT".indexOf(m[2] || " ");
      if (windowStart !== null && now() >= windowStart && now() < windowStart + args.seconds) { rates.push(rate); }
    }
  };
  miner.stdout.on("data", onOutput); miner.stderr.on("data", onOutput);
  const [ status ] = await once(miner, "close");
  closed = true; clearTimeout(deadline); process.off("exit", killMiner);
  // The server callback assigns client, which control flow analysis cannot see here.
  clearTimeout(timer); client?.destroy(); server.close();
  jobsLog.end(); sharesLog.end(); log.end();
  const valid = accepted * args.work / args.seconds;
  const summary = { algo: args.algo, dev, seconds: args.seconds, work_per_share: args.work, cadence: args.cadence ?? `exp:${args.interval}:${args.seed}`,
    jobs, accepted, stale, outside_window: outside, valid_rate: valid, valid_rate_rel_sd: accepted ? 1 / Math.sqrt(accepted) : null,
    reported_rate: rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : null, reported_windows: rates.length, status,
    timed_out: timedOut, error, complete: stopping && !timedOut && !error && accepted > 0 };
  fs.writeFileSync(path.join(args.out, "summary.json"), JSON.stringify(summary, null, 2) + "\n");
  // A development container runs as root: hand the results to the checkout's owner.
  const { uid, gid } = fs.statSync(repo);
  if (process.getuid?.() === 0 && uid !== 0) {
    for (const name of fs.readdirSync(args.out)) { fs.chownSync(path.join(args.out, name), uid, gid); }
    // and the root-owned directories above them, up to the checkout
    for (let dir = path.resolve(args.out); dir.startsWith(repo + path.sep) && !fs.statSync(dir).uid; dir = path.dirname(dir)) {
      fs.chownSync(dir, uid, gid);
    }
  }
  return summary;
}

if (require.main === module) {
  replay(parseArgs(process.argv.slice(2))).then((summary) => {
    console.log(JSON.stringify(summary));
    if (!summary.complete) { process.exitCode = 1; }
  }).catch((error) => { console.error(error); process.exitCode = 1; });
}
module.exports = { exponentialCadence, parseCadence, replayPool, parseArgs };
