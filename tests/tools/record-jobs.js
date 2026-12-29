"use strict";

// Record a live pool's job cadence for tests/tools/live-replay.js. It logs in and logs jobs only: it never hashes and
// never submits a share. Use an address the coin's project publishes or one already configured for your own miner.
//
//   node tests/tools/record-jobs.js <login|conflux|kaspa|xelis|eth> <host[/ip]:port[tls]> <address[.worker]> <seconds> <out.tsv>
//     [login algorithm]
// `/ip` connects to that address under the host's name (for a pool whose name the local resolver does not answer).
//
// The output is the replay's cadence format (`<seconds since the previous job>\t<1 new block | 0 refresh>`) with each
// job's id, height and clean flag as a trailing comment. A job is a new block when its height (or, without heights,
// the Ethash seed or XELIS clean flag) says so; dialects with neither count every job as a new block.
const fs = require("node:fs");
const net = require("node:net");
const tls = require("node:tls");

/** Classify one pool message: null if it is not a job, else its id, height and whether it starts a new block. */
function jobOf(dialect, message, last) {
  const p = message?.params;
  if (dialect === "login") {
    const job = message?.method === "job" ? p : message?.result?.job;
    if (job && typeof job === "object") {
      const height = job.height ?? null;
      return { id: String(job.job_id), height, clean: null, newBlock: height === null || height !== last.height };
    }
  }
  if (message?.method !== "mining.notify" || !Array.isArray(p)) { return null; }
  // A mo-native login pool forwards a coin's own notify (MoneroOcean sends Etchash in the eth form).
  if (dialect === "login" && message.algo === "etchash") { return jobOf("eth", message, last); }
  if (dialect === "conflux") { return { id: String(p[0]), height: p[1], clean: null, newBlock: p[1] !== last.height }; }
  if (dialect === "eth") { return { id: String(p[0]), height: null, clean: p[3] ?? null, newBlock: p[3] !== false || p[1] !== last.seed, seed: p[1] }; }
  if (dialect === "xelis") { return { id: String(p[0]), height: null, clean: p[4] ?? null, newBlock: p[4] !== false }; }
  return { id: String(p[0]), height: null, clean: null, newBlock: true };
}

function handshake(dialect, address, algo) {
  const agent = "MoM job recorder";
  if (dialect === "login") {
    return [{ id: 1, jsonrpc: "2.0", method: "login",
      params: { login: address, pass: "jobs-only", agent, algo: [ algo ], "algo-perf": { [algo ?? ""]: 1 }, extensions: [ "mo-native" ]}}];
  }
  if (dialect === "conflux") { return [{ id: 1, jsonrpc: "2.0", method: "mining.subscribe", params: [ address, "" ]}]; }
  const subscribe = { id: 1, jsonrpc: "2.0", method: "mining.subscribe", params: dialect === "xelis" ? [ agent, [ "xel/v3" ]] : [ agent ]};
  const [ wallet = "", worker = "recorder" ] = address.split(".");
  const authorize = { id: 2, jsonrpc: "2.0", method: "mining.authorize",
    params: dialect === "xelis" ? [ wallet, worker, "x" ] : [ address, "x" ]};
  return [ subscribe, authorize ];
}

function main() {
  const [ dialect = "", endpoint = "", address = "", seconds = "", out = "", algo ] = process.argv.slice(2);
  const m = /^([a-z0-9.-]+)(?:\/([0-9a-f.:]+))?:(\d+)(tls)?$/i.exec(endpoint);
  if (![ "login", "conflux", "kaspa", "xelis", "eth" ].includes(dialect) || !m || !address || !(Number(seconds) > 0) || !out ||
      (dialect === "login") !== Boolean(algo)) {
    throw new Error("usage: record-jobs.js <login|conflux|kaspa|xelis|eth> <host[/ip]:port[tls]> <address> <seconds> <out.tsv> [login algorithm]");
  }
  const [ , host = "", ip, port = "", secure ] = m;
  // Only jobs are read and nothing is submitted, so the certificate is not checked.
  const socket = secure ? tls.connect({ host: ip || host, port: Number(port), servername: host, rejectUnauthorized: false })
    : net.connect({ host: ip || host, port: Number(port) });
  const output = fs.createWriteStream(out);
  output.write(`# ${dialect} ${host}:${port} from ${new Date().toISOString()}, ${seconds} s, jobs only\n`);
  const last = {};
  let previous = 0, jobs = 0, input = "";
  socket.on(secure ? "secureConnect" : "connect", () => {
    for (const message of handshake(dialect, address, algo)) { socket.write(JSON.stringify(message) + "\n"); }
    setTimeout(() => socket.destroy(), Number(seconds) * 1000);
  });
  socket.on("data", (bytes) => {
    input += bytes.toString("utf8");
    let end;
    while ((end = input.indexOf("\n")) !== -1) {
      const line = input.slice(0, end); input = input.slice(end + 1);
      let message;
      try { message = JSON.parse(line); } catch { continue; }
      if (message?.error) { console.error("pool error:", JSON.stringify(message.error)); }
      const job = jobOf(dialect, message, last);
      if (!job) { continue; }
      const now = Date.now() / 1000;
      // The replay pushes its first job at login, so the first recorded job is only a comment.
      const note = `# ${job.id} ${job.height ?? "-"} ${job.clean ?? "-"}`;
      output.write(jobs ? `${(now - previous).toFixed(3)}\t${job.newBlock ? 1 : 0}\t${note}\n` : `${note}\n`);
      previous = now; ++jobs; last.height = job.height; last.seed = job.seed;
    }
  });
  socket.on("error", (error) => { console.error(error.message); process.exitCode = 1; });
  socket.on("close", () => { output.end(); console.log(`${jobs} jobs recorded in ${out}`); if (!jobs) { process.exitCode = 1; } });
}

if (require.main === module) { main(); }
module.exports = { jobOf, handshake };
