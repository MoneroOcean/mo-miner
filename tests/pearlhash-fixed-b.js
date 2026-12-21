"use strict";

const assert = require("node:assert/strict");
const { spawn, spawnSync } = require("node:child_process");
const path = require("node:path");
const test = require("node:test");
const policy = require("../compiler-policy");
const { parseDeviceEntry, validatePearlHashShape } = require("../gpu-tuning");

const root = path.join(__dirname, "..");
const vendor = process.env["MOM_GPU_BACKEND"] || "";
const attempts = 6;
const winnerSlots = 4;

// Opt-in check for a fixed-B shared route (Arc B580 or Linux SM 6.1). The vectors run in test mode and start with a
// fresh B. Mine the benchmark header with MOM_PEARLHASH_CHK, once keeping B and once
// with MOM_PEARLHASH_FIXED_B=0, which keeps B's seed but prepares B again for every attempt. Every attempt prints the
// checksum of all its tile transcripts, its winner count and both commitments (cA keys every jackpot, cB seeds B's
// noise); with MOM_PEARLHASH_CHK_TARGET lending the benchmark a target it also prints its winners with their jackpots
// and a digest of each winner's PlainProof, whose B openings come from the kept seed and leaves. Equal lines mean the
// kept B gives bit for bit what a freshly prepared one gives.
/** @typedef {{tile: string, jackpot: string}} Winner */
/** @typedef {{tile: string, bSeed: string, proofBytes: string, digest: string}} Claim */
/** @typedef {{seed: string, bSeed: string, kept: string, chk: string, found: number, cA: string, cB: string,
 * winners: Winner[], claims: Claim[]}} Attempt */
const attemptLine = new RegExp("PEARLHASH_CHK dev=\\S+ seed=(\\d+) b_seed=(\\d+) b_kept=([01]) chk=([0-9a-f]{8}) " +
  "found=(\\d+) cA=([0-9a-f]{64}) cB=([0-9a-f]{64})", "u");
const winnerLine = /PEARLHASH_CHK_WINNER seed=(\d+) (row=\d+ col=\d+) jackpot=([0-9a-f]{64})/u;
const claimLine = /PEARLHASH_CHK_CLAIM seed=(\d+) b_seed=(\d+) (row=\d+ col=\d+) proof_bytes=(\d+) proof_fnv=([0-9a-f]{16})/u;

// The GPU job the miner itself would benchmark, without the backend annotation of the algorithms report.
function benchmarkProfile() {
  const result = spawnSync(process.execPath, [ "mom.js", "algos" ], { cwd: root, encoding: "utf8", timeout: 600000 });
  const report = /MOM_ALGORITHMS\s+(\{[^\r\n]+\})/u.exec(`${result.stdout}\n${result.stderr}`);
  assert.ok(report && report[1], "mom.js algos printed no MOM_ALGORITHMS report");
  const reported = JSON.parse(report[1])["pearlhash"];
  assert.ok(typeof reported === "string" && reported.startsWith("gpu"), "PearlHash has no GPU benchmark device here");
  const { dev } = policy.parseReportedAlgoParam(reported);
  const { tuning, processes } = parseDeviceEntry(dev, "pearlhash");
  assert.equal(processes, 1, "PearlHash fixed B requires one worker's attempt sequence");
  const { m, n } = validatePearlHashShape(tuning.m, tuning.n, tuning.k, tuning.rank, "Reported PearlHash profile");
  // Both shared routes hash one jackpot per 16x16 tile. Set the inclusive u256 target for about 1.34 hits
  // per attempt, matching the original B580 target exactly at its 2^27 tiles.
  const tiles = BigInt(m / 16) * BigInt(n / 16);
  const target = (43n << 256n) / (32n * tiles) - 1n;
  return { dev, target };
}

/** @param {string} dev @param {Record<string, string>} extra @returns {Promise<Attempt[]>} */
function mine(dev, extra) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [ "mom.js", "bench", "pearlhash", "--job.dev", dev ], {
      cwd: root, stdio: [ "pipe", "pipe", "pipe" ],
      env: { ...process.env, MOM_PEARLHASH_CHK: "1", MOM_BENCHMARK_CONTROL_STDIN: "1",
        MOM_PEARLHASH_FIXED_B: "1", MOM_PEARLHASH_CHK_TARGET: "", ...extra },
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
            found: Number(found), cA: String(cA), cB: String(cB), winners: [], claims: []});
        }
        // A winner or claim line follows its attempt's line; one more attempt is awaited before closing.
        const owner = seen.find(entry => entry.seed === (winner || claim)?.[1]);
        if (owner && winner) { owner.winners.push({ tile: String(winner[2]), jackpot: String(winner[3]) }); }
        if (owner && claim) {
          owner.claims.push({ bSeed: String(claim[2]), tile: String(claim[3]), proofBytes: String(claim[4]),
            digest: String(claim[5]) });
        }
      }
      if (seen.length > attempts) { close(); }
    };
    // Only stderr carries these records. Keep its partial lines independent of benchmark stdout.
    child.stdout.resume();
    child.stderr.on("data", read);
    child.stdin.on("error", () => { /* the benchmark may exit before the close request is written */ });
    child.on("error", reject);
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0 || seen.length <= attempts) {
        reject(new Error(`PearlHash benchmark exited with status ${code} after ${seen.length} of ${attempts + 1} attempts:\n${output}`));
      } else {
        /** @param {{tile: string}} a @param {{tile: string}} b */
        const byTile = (a, b) => a.tile.localeCompare(b.tile);
        resolve(seen.slice(0, attempts).map(entry =>
          ({ ...entry, winners: entry.winners.sort(byTile), claims: entry.claims.sort(byTile) })));
      }
    });
  });
}

/** @param {Attempt[]} kept @param {Attempt[]} fresh @param {bigint} target */
function assertSameAttempts(kept, fresh, target) {
  assert.ok(fresh.every(attempt => attempt.kept === "0"),
    "MOM_PEARLHASH_FIXED_B=0 still kept B: this route is not governed by the comparison knob");
  const first = kept[0];
  assert.ok(first && first.kept === "0" && first.seed === first.bSeed, "the first attempt of a header must prepare B");
  const reusedFirstB = kept.slice(1).every(attempt =>
    attempt.kept === "1" && attempt.bSeed === first.seed && attempt.seed !== attempt.bSeed);
  assert.ok(reusedFirstB, "the retained attempt must use the first attempt's B seed and a new A seed");
  let winningAttempts = 0, winners = 0;
  for (const [ index, attempt ] of kept.entries()) {
    const other = fresh[index];
    assert.ok(other, `attempt ${index} is missing from the run that prepares B again`);
    // More winners than slots keep a schedule-dependent subset: compare the count alone then.
    const complete = attempt.found <= winnerSlots;
    assert.deepEqual(
      { ...attempt, kept: "0", winners: complete ? attempt.winners : [], claims: complete ? attempt.claims : []},
      { ...other, winners: complete ? other.winners : [], claims: complete ? other.claims : []},
      `attempt ${index} differs with a kept B`);
    assert.notEqual(attempt.chk, "00000000", "the search checksum was not computed");
    if (complete) {
      const tiles = attempt.winners.map(winner => winner.tile);
      assert.equal(tiles.length, attempt.found, "a winner line is missing or duplicated");
      assert.equal(new Set(tiles).size, attempt.found, "winner lines must identify each winning tile once");
      assert.deepEqual(attempt.claims.map(claim => claim.tile), tiles, "each winning tile must have a claim");
      assert.ok(attempt.claims.every(claim => claim.bSeed === attempt.bSeed && Number(claim.proofBytes) > 0),
        "claim must use the attempt's B seed and include a PlainProof");
      for (const winner of attempt.winners) {
        const jackpot = Buffer.from(winner.jackpot, "hex").reverse().toString("hex");
        assert.ok(BigInt(`0x${jackpot}`) <= target, "winner jackpot exceeds the search target");
      }
      if (attempt.kept === "1" && attempt.found > 0) {
        winningAttempts++;
        winners += attempt.found;
      }
    }
  }
  assert.equal(new Set(kept.map(attempt => attempt.seed)).size, attempts, "attempts repeated a seed");
  assert.equal(new Set(kept.map(attempt => attempt.cA)).size, attempts, "attempts repeated an A commitment");
  assert.equal(new Set(kept.map(attempt => attempt.cB)).size, 1, "B's commitment changed within one header");
  return { winningAttempts, winners };
}

test.describe("PearlHash fixed B", { concurrency: false }, () => {
  test("attempts that keep B match attempts that prepare it again", { timeout: 90 * 60 * 1000 }, async () => {
    assert.ok([ "intel", "nvidia", "amd" ].includes(vendor), "Set MOM_GPU_BACKEND to one GPU vendor");
    const { dev, target } = benchmarkProfile();
    const noTarget = await mine(dev, {});
    assert.ok(noTarget.every(attempt => attempt.found === 0), "the benchmark without a target reported a winner");
    assertSameAttempts(noTarget, await mine(dev, { MOM_PEARLHASH_FIXED_B: "0" }), 0n);
    const lent = target.toString(16).padStart(64, "0");
    const kept = await mine(dev, { MOM_PEARLHASH_CHK_TARGET: lent });
    const fresh = await mine(dev, { MOM_PEARLHASH_CHK_TARGET: lent, MOM_PEARLHASH_FIXED_B: "0" });
    const { winningAttempts, winners } = assertSameAttempts(kept, fresh, target);
    assert.ok(winningAttempts >= 2, "fewer than two attempts with a kept B had 1–4 matching winner claims");
    console.log(`PEARLHASH_FIXED_B dev=${dev} attempts=${2 * attempts} winning_attempts=${winningAttempts} ` +
      `winners=${winners} target=${lent} match=true`);
  });
});
