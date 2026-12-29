"use strict";

const { test, assert, path, assertProperties, assertRows, expectRun, read, withEnv } = require("./common/host-test");

const { parseRate, parseReadmePerformance, platformColumns } = require("../scripts/readme-performance");
const { gpuAlgos, requestedAlgos } = require("./common/gpu-test-modes");
const opts = require("../opts");
const createCli = require("../miner/cli");

test.describe("README performance contracts", { concurrency: false }, () => {
  const alignedMarkdownFiles = [ "README.md", "DEVELOPMENT.md", "GPU-CONFIG.md" ];

  function readMarkdown(file = "README.md") {
    return read(file);
  }

  function trimCell(cell) { return cell.trim(); }

  function splitCells(line) { return line.split("|").slice(1, -1).map(trimCell); }

  function requiredRate(text) {
    const rate = parseRate(text);
    assert.ok(rate, `Expected a numeric rate in ${text}`);
    return rate;
  }

  function performanceTable() {
    const markdown = readMarkdown();
    const start = markdown.indexOf("| Algo / coin / pool");
    assert.notEqual(start, -1, "README performance table must exist");
    return markdown.slice(start, markdown.indexOf("\n\n", start));
  }

  // A reference is a same-GPU peer's name or a measured hardware limit, optionally for one OS only;
  // `pending` cells show the rate without a percentage until one is measured.
  const limitReference = /^(?:memory|compute|tensor) limit(?: \((?:Linux|Windows)\))?$/;

  function assertRateEvidence(cells) {
    const evidence = cells[4] || "";
    assert.doesNotMatch(evidence, /[*[\],]|estimate|best peer|Hashrate|No peer/i, `plain reference expected: ${evidence}`);
    if (evidence.includes("limit")) { assert.match(evidence, limitReference); }
    for (const cell of cells.slice(2, 4)) {
      if (!parseRate(cell)) { continue; }
      if (evidence === "pending") {
        assert.match(cell, /^[0-9]+(?:\.[0-9]+)?\s+(g\/s|I\/s|Sol\/s|[KMGTP]?H\/s)$/);
      } else {
        assert.match(cell, /\(\d+%\)$/);
      }
    }
  }

  test("documentation table columns stay source-aligned", () => {
    for (const file of alignedMarkdownFiles) {
      const lines = readMarkdown(file).split(/\r?\n/);
      let header;
      for (const [ index, line ] of lines.entries()) {
        if (!line.startsWith("|")) {
          header = undefined;
          continue;
        }
        const offsets = Array.from(line.matchAll(/\|/g), match => match.index);
        if (!header) {
          header = { line: index + 1, offsets };
        } else {
          assert.deepEqual(offsets, header.offsets,
            `${file}:${index + 1} must align with table header at line ${header.line}`);
        }
      }
    }
  });

  test("README contains measured references for every supported GPU algorithm", () => {
    const rows = parseReadmePerformance(readMarkdown());
    // Verthash's 1.20-GiB external dataset is intentionally absent from ordinary deploy tests. A variant group
    // (`pearlhash` FP8) follows its algorithm's own group.
    const plain = rows.filter((row) => row.variant === undefined);
    assert.deepEqual(plain.map((row) => row.algo).sort(), [ ...new Set([ ...gpuAlgos, "verthash" ]) ].sort());
    assert.equal(new Set(rows.map((row) => `${row.algo} ${row.variant || ""}`)).size, rows.length);
    for (const [ index, row ] of rows.entries()) {
      if (row.variant !== undefined) { assert.equal(rows[index - 1]?.algo, row.algo); }
    }
    for (const row of rows) {
      const platforms = Object.keys(row.performance);
      assert.ok(platforms.length, `${row.algo} must have a release performance reference`);
      assert.ok(platforms.every((platform) => platformColumns[platform]),
        `${row.algo} has an unknown performance platform`);
      for (const rate of Object.values(row.performance)) { assert.ok(rate.value > 0); }
    }
  });

  test("README groups A770 immediately after B580", () => {
    const rows = performanceTable().split("\n").slice(2).map(splitCells);
    for (let index = 0; index < rows.length; index += 4) {
      assert.deepEqual(rows.slice(index, index + 4).map((cells) => cells[1]), [ "B580", "A770", "5060 Ti", "9060 XT" ]);
    }
  });

  test("numeric README rates retain comparison evidence", () => {
    const table = performanceTable();
    assert.doesNotMatch(table, /MoM\/search|\/local|\(local reference\)|Reference unavailable/);
    for (const line of table.split("\n").slice(2)) { assertRateEvidence(splitCells(line)); }
  });

  test("README references are a peer, a measured limit or pending", () => {
    assertRateEvidence([ "", "B580", "42.88 MH/s (78%)", "43.73 MH/s (79%)", "memory limit (Linux)" ]);
    assertRateEvidence([ "", "A770", "93.79 TH/s (93%)", "89.00 TH/s (89%)", "tensor limit (Linux)" ]);
    assertRateEvidence([ "", "5060 Ti", "26.08 MH/s (100%)", "26.04 MH/s (100%)", "PeerA (Linux)" ]);
    assertRateEvidence([ "", "B580", "1.68 g/s", "1.57 g/s", "pending" ]);
    assertRows([
      [ "", "A770", "13.96 MH/s (148%*)", "-", "PeerB*" ],
      [ "", "A770", "5.12 g/s (69%)", "-", "best peer" ],
      [ "", "B580", "1.68 g/s (148%)", "-", "pending" ],
      [ "", "B580", "1.68 g/s", "-", "PeerA" ],
      [ "", "B580", "1.68 g/s (95%)", "-", "PeerC [2]" ],
      [ "", "B580", "1.68 g/s (95%)", "-", "PeerC, Hashrate.no" ],
      [ "", "B580", "1.68 g/s (95%)", "-", "XMX limit" ],
    ], (cells) => assert.throws(() => assertRateEvidence(cells)));
  });

  const c29Rows = [
    "| `c29` / TARI / MO | B580 | 4.55 g/s (100%*) | 4.75 g/s (100%*) | best found* |",
    "| | 5060 Ti | 6.32 g/s (85%) | 6.28 g/s (85%) | PeerC |",
    "| | 9060 XT | 6.15 g/s (106%) | 5.95 g/s (103%) | PeerC |",
  ];

  function c29Table(rows = c29Rows) {
    return [
      "| Algo / coin / pool | GPU | Linux | Windows | Reference / evidence |",
      "| --- | --- | --- | --- | --- |",
      ...rows, "",
    ].join("\n");
  }

  test("A770 rows cannot overwrite any of the six existing release platforms", () => {
    const baseline = parseReadmePerformance(c29Table());
    assert.equal(Object.keys(baseline[0]?.performance || {}).length, 6);
    const first = c29Rows[0];
    assert.ok(first);
    for (let index = 0; index <= c29Rows.length; ++index) {
      const rows = [ ...c29Rows ];
      const algo = index === 0 ? "`c29` / TARI / MO" : "";
      if (index === 0) { rows[0] = first.replace("`c29` / TARI / MO", ""); }
      rows.splice(index, 0, `| ${algo} | A770 | 99.99 g/s | - | Reference unavailable |`);
      assert.deepEqual(parseReadmePerformance(c29Table(rows)), baseline);
    }
    const markdown = readMarkdown();
    const withoutA770 = markdown.split("\n").filter((line) =>
      !line.startsWith("|") || splitCells(line)[1] !== "A770").join("\n");
    assert.deepEqual(parseReadmePerformance(markdown), parseReadmePerformance(withoutA770));
  });

  test("cross-OS same-GPU references keep plain percentages in both cells", () => {
    const rows = performanceTable().split("\n").slice(2).map(splitCells);
    for (const cells of rows.filter((row) => /\((Linux|Windows)\)$/.test(row[4] || ""))) {
      for (const cell of cells.slice(2, 4)) {
        if (parseRate(cell || "")) { assert.match(cell || "", /\(\d+%\)$/); }
      }
    }
  });

  test("README lists every supported GPU algorithm in one memory class", () => {
    const markdown = readMarkdown();
    const start = markdown.indexOf("## GPU memory requirements");
    const end = markdown.indexOf("\n# Install", start);
    assert.ok(start >= 0 && end > start, "GPU memory requirements section must exist");
    const listItems = [ ...markdown.slice(start,
      end).matchAll(/^- [^\n]*(?:\n {2}[^\n]*)*/gm) ].map((match) => match[0]);
    const listed = listItems.flatMap((item) => [ ...item.matchAll(/`([^`]+)`/g) ].map((match) => match[1]));
    const expected = [ ...new Set([ ...gpuAlgos, "verthash" ]) ];
    assert.equal(listed.length, expected.length, "each GPU algorithm must appear exactly once");
    assert.deepEqual([ ...listed ].sort(), [ ...expected ].sort());
  });

  test("README rate parser normalizes mining units", () => {
    assert.equal(requiredRate("2.82 g/s").value, 2.82);
    assert.equal(requiredRate("36.80 I/s (80%)").value, 36.8);
    assert.equal(requiredRate("14.74 Sol/s (104%)").value, 14.74);
    assert.equal(requiredRate("20.97 MH/s (110%)").value, 20.97e6);
    assert.equal(requiredRate("51.97 TH/s (149%)").value, 51.97e12);
    assert.equal(requiredRate("1.25 PH/s").value, 1.25e15);
    assert.equal(parseRate("-"), null);
    assert.equal(parseRate("unsupported*"), null);
  });

  test("README performance parser accepts combined algo and coin cells", () => {
    const markdown = c29Table();
    const [ row ] = parseReadmePerformance(markdown);
    assert.ok(row);
    assert.equal(row.algo, "c29");
    assert.deepEqual(Object.keys(row.performance).sort(),
      [ "amd-linux", "amd-windows", "intel-linux", "intel-windows", "nvidia-linux", "nvidia-windows" ]);
    assert.throws(() => parseReadmePerformance(markdown.replace("`c29`", "`c29 & whoami`")), /invalid algorithm name/);
    const fp8 = markdown.replace("`c29` / TARI / MO", "`pearlhash` FP8 / PRL");
    assert.deepEqual(parseReadmePerformance(fp8).map((parsed) => [ parsed.algo, parsed.variant ]), [[ "pearlhash", "FP8" ]]);
    assert.throws(() => parseReadmePerformance(markdown.replace("`c29` / TARI", "`c29` FP8 / TARI")), /unknown c29 variant/);
    assert.throws(() => parseReadmePerformance(fp8.replace(" FP8 ", " FP16 ")), /unknown pearlhash variant/);
  });

  test("README benchmark examples parse without shell-specific JSON quoting", () => {
    const markdown = readMarkdown();
    const examples = [ ...markdown.matchAll(/^\.\/mom bench (\S+) --job\.dev "([^"\n]+)"$/gm) ];
    assert.equal(examples.length, 4);
    for (const example of examples) {
      const algo = example[1];
      const dev = example[2];
      if (!algo || !dev) { throw new Error("README benchmark example is incomplete"); }
      const opt = opts.create_default_opts();
      const cli = createCli({ o: { ...opts, print_help: (message) => {
        throw new Error(message || "Invalid README benchmark command");
      } }, opt, normalizeAlgoName: (value) => value });
      assert.equal(cli([ "node", "mom.js", "bench", algo, "--job.dev", dev ],
        { result: "", result_hash_hex: null, thread_tested: 0 }), "bench");
      assertProperties(opt.job, { algo, dev });
    }
  });

  test("MOM_GPU_TEST_ALGO is validated without leaking the environment", () => {
    const previous = process.env["MOM_GPU_TEST_ALGO"];
    const firstAlgo = gpuAlgos[0];
    assert.ok(firstAlgo, "GPU algorithm list is empty");
    withEnv({ MOM_GPU_TEST_ALGO: firstAlgo }, () => {
      assert.deepEqual(requestedAlgos(), [ firstAlgo ]);
      process.env["MOM_GPU_TEST_ALGO"] = "not-a-gpu-algo";
      assert.throws(() => requestedAlgos(), /Unknown MOM_GPU_TEST_ALGO/);
    });
    assert.equal(process.env["MOM_GPU_TEST_ALGO"], previous);
  });
  test("the command line names each row's variant for one platform", () => {
    const result = expectRun(process.execPath, [
      require.resolve("../scripts/readme-performance"), path.join(__dirname, "../README.md"), "nvidia-linux",
    ]);
    const rows = JSON.parse(result.stdout);
    const names = rows.map((row) => row.variant === undefined ? row.algo : `${row.algo}/${row.variant}`);
    assert.equal(new Set(names).size, names.length, names.join(", "));
  });
});
