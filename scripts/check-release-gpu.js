"use strict";

// GPU release gate: one vendor's correctness vectors and README rates, run on the published archive itself (what
// release.yml uploads, not a rebuilt or Engineering Mode miner). Run it from a checkout of the release tag, whose tests
// and README belong to the archive, on a host with the named card and the archive's published ARCHIVE.sha256 beside it.
// A missing or hidden device fails both lanes: the vectors require the GPU and the rates find no GPU job.
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), { spawnSync } = require("node:child_process");
const { runProducerCli, checkBuild, fileHash } = require("./build-source-inputs");
const { checkNativeExecutable } = require("./check-native-release");
const { nativeNoticeName } = require("./package-native-release");
const { parseReadmePerformance, platformColumns } = require("./readme-performance");
const benchmark = require("./benchmark-gpu-algos");

const usage = "Usage: check-release-gpu.js ARCHIVE intel|nvidia|amd [ALGO...] [--readme README.md] [--min-share 0.97]";

/** Verify ARCHIVE against its published ARCHIVE.sha256 and unpack its two members into the empty directory stage.
 * @param {string} archive @param {string} stage @returns {{executable: string, sha256: string}} */
function unpackReleaseArchive(archive, stage) {
  const [ expected, name ] = fs.readFileSync(archive + ".sha256", "utf8").trim().split(/\s+/);
  if (name !== path.basename(archive) || fileHash(archive) !== expected) {
    throw new Error("Release archive does not match its published " + path.basename(archive) + ".sha256");
  }
  const windows = archive.endsWith(".zip"), executable = windows ? "mom.exe" : "mom";
  checkBuild(windows === (process.platform === "win32") && (windows || archive.endsWith(".tgz")),
    "Check the Linux .tgz on Linux and the Windows .zip on Windows");
  const tar = (/** @type {string[]} */ args) => {
    const result = spawnSync("tar", args, { cwd: stage, encoding: "utf8", maxBuffer: 1 << 20 });
    if (result.status !== 0) { throw new Error("tar " + args[0] + " failed: " + (result.stderr || result.error)); }
    return result.stdout;
  };
  const members = tar([ "-tf", archive ]).split(/\r?\n/).filter(Boolean).sort();
  if (members.join("\n") !== [ nativeNoticeName, executable ].sort().join("\n")) {
    throw new Error("Release archive must hold exactly " + executable + " and " + nativeNoticeName + ": " + members.join(", "));
  }
  tar([ "-xf", archive ]);
  return { executable: path.join(stage, executable), sha256: fileHash(path.join(stage, executable)) };
}

/** Evaluate one algorithm's benchmark result against its README cell and minimum share.
 * @param {import("./benchmark-gpu-algos").BenchmarkResult | undefined} result
 * @param {{ value: number } | undefined} cell
 * @param {number} minShare */
function ratePasses(result, cell, minShare) {
  const samples = [ ...result?.samples || [] ].sort((a, b) => a.value_per_second - b.value_per_second);
  const median = samples[Math.floor(samples.length / 2)], share = cell && median && median.value_per_second / cell.value;
  return {
    median,
    share,
    passed: result?.status === "ok" && median !== undefined && (share === undefined || share >= minShare),
  };
}

/** @param {string[]} argv */
async function main(argv) {
  const options = { readme: path.resolve(__dirname, "..", "README.md"), minShare: 0.97 }, positional = [];
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index] || "";
    if (arg === "--readme") { options.readme = path.resolve(argv[++index] || ""); } else if (arg === "--min-share") {
      options.minShare = Number(argv[++index]);
    } else { positional.push(arg); }
  }
  const [ archive, vendor, ...requested ] = positional, column = vendor + "-" + (process.platform === "win32" ? "windows" : "linux");
  if (!archive || !vendor || !platformColumns[column] || !(options.minShare > 0 && options.minShare <= 1)) { throw new Error(usage); }
  // The README's own rows (FP8 and other job-format variants need their own jobs, which `mom bench` does not pick).
  const cells = new Map(parseReadmePerformance(fs.readFileSync(options.readme, "utf8"))
    .filter(row => row.variant === undefined && row.performance[column]).map(row => [ row.algo, row.performance[column] ]));
  const algos = requested.length ? requested : [ ...cells.keys() ], stage = fs.mkdtempSync(path.join(os.tmpdir(), "mom-release-gpu-"));
  /** @type {string[]} */ const failed = [];
  try {
    const { executable, sha256 } = unpackReleaseArchive(path.resolve(archive), stage);
    for (const algo of algos) {
      try {
        checkNativeExecutable(executable, sha256, "gpu", { gpu: { vendor, algo }});
        console.log(`[release-gpu] ${algo}: vectors pass`);
      } catch (error) {
        const { message, stdout = "", stderr = "" } = /** @type {Error & {stdout?: string, stderr?: string}} */ (error);
        failed.push(algo + " vectors");
        console.log(`[release-gpu] ${algo}: vectors FAIL: ${message}\n${(stdout + stderr).split("\n").slice(-40).join("\n")}`);
      }
    }
    // Rates come from `mom bench` with the discovered job of each algorithm. MOM_GPU_BACKEND picks the vendor's card on a
    // host with several GPUs. Each run discards three windows of about 10 s and compares the median of the next six.
    process.env["MOM_GPU_BACKEND"] = vendor;
    const report = path.join(stage, "rates.json");
    await benchmark.main({ outputPath: report, label: "release " + column, samplesWanted: 6, warmupSamples: 3,
      timeoutMs: 15 * 60 * 1000, requested: algos, backend: undefined, executable })
      .catch(error => console.log("[release-gpu] rates: " + (error instanceof Error ? error.message : error)));
    /** @type {import("./benchmark-gpu-algos").BenchmarkResult[]} */
    const results = fs.existsSync(report) ? JSON.parse(fs.readFileSync(report, "utf8")).results : [];
    for (const algo of algos) {
      const result = results.find(item => item.algo === algo), cell = cells.get(algo);
      const { median, share, passed } = ratePasses(result, cell, options.minShare);
      if (!passed) { failed.push(algo + " rate"); }
      console.log(`[release-gpu] ${algo}: ${median ? median.value + " " + median.unit : "no rate"} (${result?.status || "not run"}), ` +
        (cell ? `README ${cell.displayValue} ${cell.unit}, ${share !== undefined ? (100 * share).toFixed(1) + " %" : "-"}` : "no README cell") +
        (passed ? "" : ", FAIL"));
    }
  } finally { fs.rmSync(stage, { recursive: true, force: true }); }
  if (failed.length) { throw new Error("GPU release gate failed: " + failed.join(", ")); }
  console.log(`[release-gpu] ${archive}: ${algos.length} algorithms pass on ${column}`);
}

module.exports = { ratePasses, unpackReleaseArchive };
runProducerCli(require.main === module, null, main);
