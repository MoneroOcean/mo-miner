"use strict";

const assert = require("node:assert/strict");
const { spawn, spawnSync } = require("node:child_process");
const path = require("node:path");
const test = require("node:test");
const policy = require("../compiler-policy");

const root = path.join(__dirname, "..");
const vendor = process.env["MOM_GPU_BACKEND"] || "";
const attempts = 6;
// One tile in about 2^26.6 wins, a little over one winner per attempt at the shapes of 2^27 tiles.
const easyTarget = "0000002a" + "f".repeat(56);

// Opt-in check for a GPU whose PearlHash route keeps B between the attempts of one header (Arc B580 class): the vectors
// run in test mode, which keeps nothing. Mine the benchmark header with MOM_PEARLHASH_CHK, once keeping B and once
// with MOM_PEARLHASH_FIXED_B=0, which keeps B's seed but prepares B again for every attempt. Every attempt prints the
// checksum of all its tile transcripts, its winner count and both commitments (cA keys every jackpot, cB seeds B's
// noise); with MOM_PEARLHASH_CHK_TARGET lending the benchmark a target it also prints its winners with their jackpots
// and a digest of each winner's PlainProof, whose B openings come from the kept seed and leaves. Equal lines mean the
// kept B gives bit for bit what a freshly prepared one gives.
/** @typedef {{seed: string, bSeed: string, kept: string, chk: string, found: string, cA: string, cB: string,
 * winners: string[], claims: string[]}} Attempt */
const attemptLine = new RegExp("PEARLHASH_CHK dev=\\S+ seed=(\\d+) b_seed=(\\d+) b_kept=([01]) chk=([0-9a-f]{8}) " +
  "found=(\\d+) cA=([0-9a-f]{64}) cB=([0-9a-f]{64})", "u");
const winnerLine = /PEARLHASH_CHK_WINNER seed=(\d+) (row=\d+ col=\d+ jackpot=[0-9a-f]{64})/u;
const claimLine = /PEARLHASH_CHK_CLAIM seed=(\d+) (b_seed=\d+ row=\d+ col=\d+ proof_bytes=\d+ proof_fnv=[0-9a-f]{16})/u;

// The GPU job the miner itself would benchmark, without the backend annotation of the algorithms report.
function benchmarkDevice() {
  const result = spawnSync(process.execPath, [ "mom.js", "algos" ], { cwd: root, encoding: "utf8", timeout: 600000 });
  const report = /MOM_ALGORITHMS\s+(\{[^\r\n]+\})/u.exec(`${result.stdout}\n${result.stderr}`);
  assert.ok(report && report[1], "mom.js algos printed no MOM_ALGORITHMS report");
  const reported = JSON.parse(report[1])["pearlhash"];
  assert.ok(typeof reported === "string" && reported.startsWith("gpu"), "PearlHash has no GPU benchmark device here");
  return String(policy.parseReportedAlgoParam(reported).dev);
}

/** @param {string} dev @param {Record<string, string>} extra @returns {Promise<Attempt[]>} */
function mine(dev, extra) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [ "mom.js", "bench", "pearlhash", "--job.dev", dev ], {
      cwd: root, stdio: [ "pipe", "pipe", "pipe" ],
      env: { ...process.env, MOM_PEARLHASH_CHK: "1", MOM_BENCHMARK_CONTROL_STDIN: "1", ...extra },
    });
    /** @type {Attempt[]} */
    const seen = [];
    let pending = "", output = "", closing = false;
    // Request cooperative shutdown; never use a signal as normal GPU-test teardown.
    const close = () => {
      if (closing) { return; }
      closing = true;
      if (child.stdin.writable) { child.stdin.end("close\n"); }
    };
    const timer = setTimeout(close, 20 * 60 * 1000);
    /** @param {Buffer} chunk */
    const read = (chunk) => {
      const lines = (pending + chunk.toString()).split(/\r?\n/u);
      pending = lines.pop() || "";
      for (const text of lines) {
        output = (output + text + "\n").slice(-4000);
        const attempt = attemptLine.exec(text), winner = winnerLine.exec(text), claim = claimLine.exec(text);
        if (attempt) {
          const [ , seed, bSeed, kept, chk, found, cA, cB ] = attempt;
          seen.push({ seed: String(seed), bSeed: String(bSeed), kept: String(kept), chk: String(chk),
            found: String(found), cA: String(cA), cB: String(cB), winners: [], claims: []});
        }
        // A winner or claim line follows its attempt's line; one more attempt is awaited before closing.
        const owner = seen.find(entry => entry.seed === (winner || claim)?.[1]);
        if (owner && winner) { owner.winners.push(String(winner[2])); }
        if (owner && claim) { owner.claims.push(String(claim[2])); }
      }
      if (seen.length > attempts) { close(); }
    };
    child.stdout.on("data", read);
    child.stderr.on("data", read);
    child.stdin.on("error", () => { /* the benchmark may exit before the close request is written */ });
    child.on("error", reject);
    child.on("exit", () => {
      clearTimeout(timer);
      if (seen.length <= attempts) {
        reject(new Error(`PearlHash benchmark printed ${seen.length} of ${attempts + 1} attempts:\n${output}`));
      } else {
        resolve(seen.slice(0, attempts).map(entry =>
          ({ ...entry, winners: entry.winners.sort(), claims: entry.claims.sort() })));
      }
    });
  });
}

/** @param {Attempt[]} kept @param {Attempt[]} fresh */
function assertSameAttempts(kept, fresh) {
  assert.ok(fresh.every(attempt => attempt.kept === "0"),
    "MOM_PEARLHASH_FIXED_B=0 still kept B: this route is not governed by the comparison knob");
  assert.equal(kept[0]?.kept, "0", "the first attempt of a header must prepare B");
  assert.ok(kept.slice(1).every(attempt => attempt.kept === "1" && attempt.bSeed === kept[0]?.seed),
    "this GPU's PearlHash route prepares B for every attempt, so there is nothing to compare");
  for (const [ index, attempt ] of kept.entries()) {
    const other = fresh[index];
    assert.ok(other, `attempt ${index} is missing from the run that prepares B again`);
    // More winners than slots keep a schedule-dependent subset: compare the count alone then.
    const slots = Number(attempt.found) <= 4;
    assert.deepEqual(
      { ...attempt, kept: "0", winners: slots ? attempt.winners : [], claims: slots ? attempt.claims : []},
      { ...other, winners: slots ? other.winners : [], claims: slots ? other.claims : []},
      `attempt ${index} differs with a kept B`);
    assert.notEqual(attempt.chk, "00000000", "the search checksum was not computed");
    if (slots) {
      assert.equal(attempt.winners.length, Number(attempt.found), "a winner line is missing");
      assert.equal(attempt.claims.length, Number(attempt.found), "a claim line is missing");
    }
  }
  assert.equal(new Set(kept.map(attempt => attempt.seed)).size, attempts, "attempts repeated a seed");
  assert.equal(new Set(kept.map(attempt => attempt.cA)).size, attempts, "attempts repeated an A commitment");
  assert.equal(new Set(kept.map(attempt => attempt.cB)).size, 1, "B's commitment changed within one header");
}

test.describe("PearlHash fixed B", { concurrency: false }, () => {
  test("attempts that keep B match attempts that prepare it again", { timeout: 90 * 60 * 1000 }, async () => {
    assert.ok([ "intel", "nvidia", "amd" ].includes(vendor), "Set MOM_GPU_BACKEND to one GPU vendor");
    const dev = benchmarkDevice();
    assertSameAttempts(await mine(dev, {}), await mine(dev, { MOM_PEARLHASH_FIXED_B: "0" }));
    const kept = await mine(dev, { MOM_PEARLHASH_CHK_TARGET: easyTarget });
    assertSameAttempts(kept, await mine(dev, { MOM_PEARLHASH_CHK_TARGET: easyTarget, MOM_PEARLHASH_FIXED_B: "0" }));
    const won = kept.slice(1).filter(attempt => attempt.winners.length > 0);
    assert.ok(won.length >= 2, "fewer than two attempts with a kept B had a winner to compare");
    const winners = won.reduce((sum, attempt) => sum + attempt.winners.length, 0);
    console.log(`PEARLHASH_FIXED_B dev=${dev} attempts=${2 * attempts} winners=${winners} match=true`);
  });
});
