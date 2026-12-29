"use strict";

const { EventEmitter } = require("node:events");
const { PassThrough } = require("node:stream");
const s = require("./support");
const {
  describe, test, assert, spawnSync, fs, path, opts, helper, pool, compilerPolicy,
  formatHashrate, parseFormattedHashrate, specReporter, repoRoot,
  loadMinerWithStubs, mockPoolOptions, unexpectedPoolJob,
  withEnv, withOptionErrors, flushImmediate, mineArgv, submitResult, completeOneBenchmark,
} = s;
const {
  assertFields, assertIncludes, assertMatches, assertRows, assertThrowsEach, plainDirectoryTest, plainTempDir,
  testCases, testRows, testThrows, testValue,
} = require("../common/host-test");
const {
  minerTest, environment, loadMine, loadBench, assertBenchCommand,
  sentJob, benchCount, workerError, reportProgress, assertShutdown,
} = require("../common/logic-win-miner");
const { normalizeAlgoName } = require("../../miner/algorithms");
const testGlobal = globalThis;
const diagnostics = require("../../helper/diagnostics");
const { normalizeFingerprint } = require("../../pool/tls");

const runNode = (args, options = {}) =>
  spawnSync(process.execPath, args, { cwd: repoRoot, encoding: "utf8", timeout: 5000, ...options });

function assertCliRejected(args, pattern, { label, noStartup = true, noTypeError = false } = {}) {
  const result = runNode([ "mom.js", ...args ]);
  assert.notEqual(result.status, 0, label);
  assert.match(result.stderr, pattern, label);
  if (noStartup) { assert.doesNotMatch(result.stderr, /Cannot find module|Compute core/, label); }
  if (noTypeError) { assert.doesNotMatch(result.stderr, /TypeError|Cannot use 'in' operator/, label); }
  return result;
}

function optionTest(name, run) { test(name, () => withOptionErrors(run)); }

function testCliRejection(name, args, pattern, options) {
  test(name, () => { assertCliRejected(args, pattern, options); });
}

// Exercise the real JSON loader and startup boundary with the supplied config.
function rejectConfigFile(t, config, pattern, options = { noStartup: false }) {
  const filename = path.join(plainTempDir(t, "mom-config-test-"), "config.json");
  fs.writeFileSync(filename, JSON.stringify(config));
  return assertCliRejected([ "mine", filename ], pattern, options);
}

function applyConfig(config, opt = opts.create_default_opts()) {
  opts.apply_config(opt, config);
  return opt;
}

function parseOption(name, value, opt = opts.create_default_opts()) {
  const argument = typeof value === "string" ? value : JSON.stringify(value);
  assert.equal(opts.parse_opt(opt, "--" + name, argument), true, name);
  return opt;
}

// Parse against a fresh target each time. Saved configs arrive through the same apply_config path as files.
function parseMiningArgs(args, config) {
  const opt = opts.create_default_opts();
  const o = {
    ...opts,
    load_config: (target) => { assert.ok(config); applyConfig(config, target); },
    print_help: (message) => { throw new Error(message); },
  };
  const parse = require("../../miner/cli")({ o, opt, normalizeAlgoName });
  const state = { result: "", result_hash_hex: null, thread_tested: 0 };
  assert.equal(parse([ "node", "mom.js", "mine", ...args ], state), "mine");
  return opt;
}

const primaryConfig = (...pools) => ({ pools, pool_ids: { primary: 0, donate: null }});
const walletPool = (port, overrides) => ({ url: "pool.example", port, login: "wallet", ...overrides });

function optionsWithValidPool() {
  const opt = opts.create_default_opts();
  opt.pools = [ opts.pool_create("pool.example", 443, true, "wallet", "worker") ];
  opt.pool_ids = { active: 0, primary: 0, donate: null };
  return opt;
}

// The invalid rows every bounded numeric option shares; each option appends its own above-maximum row.
const boundedNumberCases = (fraction) => [
  [ -1, /param must be non-negative/ ],
  [ fraction, /param must be a safe integer/ ],
  [ Number.MAX_SAFE_INTEGER + 1, /param must be a safe integer/ ],
  [ "NaN", /param must be a number/ ],
  [ "Infinity", /param must be a number/ ],
];

describe("Algorithm names and pool defaults", () => {
  testRows("Cuckaroo aliases normalize to the short algorithm names", [
    [[ "c29", "cuckaroo", "cuckaroo29", "c29xtm" ], "c29" ],
    [[ "c30", "cuckaroo30", "c30ctx" ], "c30" ],
    [[ "kawpow", "kawpow1", "kawpow4" ], "kawpow" ],
  ], ([ names, expected ]) => { for (const name of names) { assert.equal(normalizeAlgoName(name), expected); } });

  test("algorithm normalization preserves empty values and rejects non-strings", () => {
    assert.equal(normalizeAlgoName("CUCKAROO"), "c29");
    assert.equal(normalizeAlgoName(null), null);
    assert.equal(normalizeAlgoName(undefined), undefined);
    assert.equal(normalizeAlgoName(""), "");
    assertRows([ 0, false, NaN, 1, true, {}, []], (value) =>
      assert.throws(() => Reflect.apply(normalizeAlgoName, null, [ value ]), TypeError));
  });

  test("MoM pool defaults to JSON login only for the canonical endpoint", () => {
    assertRows([ "mom.moneroocean.stream", "MOM.MONEROOCEAN.STREAM", "mom.moneroocean.stream." ], (host) =>
      assert.equal(opts.pool_create(host, 20001, true, "user", "pass").use_subscribe, false, host));
    assertRows([ "mom.moneroocean.stream.evil", "evil.mom.moneroocean.stream",
      "mom.moneroocean.stream..", "other.moneroocean.stream" ], (host) =>
      assert.equal(opts.pool_create(host, 20001, true, "user", "pass").use_subscribe, true, host));
    for (const [ pool, expected ] of [
      [{ url: "MOM.MONEROOCEAN.STREAM.", port: 20001, is_tls: true, login: "user", use_subscribe: true }, true ],
      [{ url: "mom.moneroocean.stream", port: 20001, is_tls: true, login: "user" }, false ],
      [{ url: "other.moneroocean.stream", port: 20001, is_tls: true, login: "user" }, true ],
    ]) {
      const opt = applyConfig(primaryConfig(pool));
      assert.equal(opt.pools[0]?.use_subscribe, expected, pool.url);
    }
  });

  test("NiceHash hosts default to nicehash mode for positional and configured pools", () => {
    assert.equal(opts.pool_create("stratum.NiceHash.com", 3333, false, "wallet", "").is_nicehash, true);
    assert.equal(opts.pool_create("pool.example", 3333, false, "wallet", "").is_nicehash, false);
    const nicehash = { ...walletPool(3333), url: "stratum.nicehash.com" };
    const configured = applyConfig(primaryConfig(nicehash, { ...nicehash, is_nicehash: false }, walletPool(3333)));
    assert.deepEqual(configured.pools.map((p) => p.is_nicehash), [ true, false, false ]);
  });

  const loadMoM = (...args) => loadMinerWithStubs({ argv: [
    "node", "mom.js", "mine", "mom.moneroocean.stream:20001tls", "user", ...args, "--bench_algo_params", "0",
  ]});

  testRows("CLI mine creates JSON-login primaries for fixed MoM algorithms", [ "c29", "kawpow", "autolykos2", "etchash" ], async (algo) => {
    const { opt } = (await loadMoM("--job.algo", algo, "--job.dev", "gpu1")).global;
    assert.equal(opt.pool_ids.primary, 0, algo);
    assert.equal(opt.job.algo, algo, algo);
    assert.equal(opt.pools[opt.pool_ids.primary]?.use_subscribe, false, algo);
  });

  test("CLI pool JSON explicitly overrides the MoM handshake default", async () => {
    const config = { url: "mom.moneroocean.stream", port: 20001, is_tls: true, login: "user", use_subscribe: true };
    const { pools } = (await loadMoM("--add.pool", JSON.stringify(config))).global.opt;
    assert.equal(pools[0]?.use_subscribe, false);
    assert.equal(pools[1]?.use_subscribe, true);
  });
});

describe("TLS certificate pin configuration", () => {
  const pin = "ab".repeat(32), colonPin = Array(32).fill("AB").join(":");
  const parsePin = (endpoint, ...args) => parseMiningArgs([ endpoint, "wallet", "--tls-fingerprint", ...args ]);
  const tlsPool = "pool.example:443tls";

  test("pool TLS accepts self-signed certificates by default without a pin", () => {
    const pool = opts.pool_create("pool.example", 443, true, "wallet", "x");
    assertFields(pool, { tls_verify: false, tls_fingerprint: "" });
  });

  test("missing and empty optional pins remain disabled", () => {
    assert.equal(normalizeFingerprint(undefined), ""); assert.equal(normalizeFingerprint(""), "");
  });
  test("plain SHA-256 pins are case insensitive", () => { assert.equal(normalizeFingerprint(pin.toUpperCase()), pin); });
  test("conventional colon-separated fingerprints normalize to 64 hex digits", () => { assert.equal(normalizeFingerprint(colonPin), pin); });
  testRows("non-string explicit pins are rejected", [ null, true, 42, {}, []],
    (value) => assert.throws(() => normalizeFingerprint(value), /SHA-256/));
  testRows("malformed, truncated, extended, or ambiguously separated pins are rejected",
    () => [ pin.slice(2), pin + "00", " " + pin, pin + "\n", "g".repeat(64), ":" + colonPin,
      colonPin.replace(":", ""), pin.slice(0, 32) + ":" + pin.slice(32) ],
    (value) => assert.throws(() => normalizeFingerprint(value), /SHA-256/));
  for (const [ name, pool, error ] of [
    [ "config pinning requires TLS instead of silently using plaintext",
      walletPool(80, { tls_fingerprint: pin }), /requires is_tls/ ],
    [ "invalid config pins fail before a connection can be created",
      walletPool(443, { is_tls: true, tls_fingerprint: "xyz" }), /SHA-256/ ],
  ]) {
    optionTest(name, () => assert.throws(() => applyConfig({ pools: [ pool ]}), error));
  }

  test("saved configs preserve per-pool pins and explicit CA verification", () => {
    const config = primaryConfig(walletPool(443, { is_tls: true, tls_fingerprint: colonPin, tls_verify: true }));
    const restored = applyConfig(opts.saved_config(applyConfig(config)));
    assertFields(restored.pools[0], { tls_fingerprint: pin, tls_verify: true });
  });
  test("CLI fingerprint applies only to the primary pool, not donation or backup pools", () => {
    const backup = { url: "backup.example", port: 443, is_tls: true, login: "wallet" };
    const opt = parsePin(tlsPool, colonPin, "--add.pool", JSON.stringify(backup));
    assert.notEqual(opt.pool_ids.primary, null);
    assert.equal(opt.pools[opt.pool_ids.primary ?? 0]?.tls_fingerprint, pin);
    assert.equal(opt.pools[0]?.tls_fingerprint, ""); assert.equal(opt.pools.at(-1)?.tls_fingerprint, "");
  });
  testThrows("CLI cannot pin a plaintext primary",
    () => parsePin("pool.example:80", pin), /TLS primary/);
  test("CLI requires a valid fingerprint argument", () => {
    assert.throws(() => parsePin(tlsPool), /Unparsed option/);
    assert.throws(() => parsePin(tlsPool, "not-a-pin"), /SHA-256/);
  });
});

describe("Automatic mining device selection and primary handshake", () => {
  const parseSwitching = (...args) => parseMiningArgs([ "switching.example:3333", "wallet", ...args ]);
  const parseJob = (job) => parseSwitching("--job", JSON.stringify(job));

  test("positional automatic mining uses pushed login jobs without a host allowlist", () => {
    const opt = parseMiningArgs([ "switching.example:3333tls", "wallet" ]);
    assertFields(opt.job, { algo: null, dev: "cpu", dev_request: undefined });
    assertFields(opt.pools[1], { use_subscribe: false, login: "wallet" });
    assert.deepEqual(opt.pools[0], opts.create_default_opts().pools[0]);
  });

  test("concrete GPU, CPU, and mixed selectors become explicit auto requests", () => {
    for (const dev of [ "gpu1", "gpu2", "cpu", "gpu1,gpu2", "cpu,gpu2^2" ]) {
      const opt = parseSwitching("--job.dev", dev);
      assertFields(opt.job, { dev, dev_request: dev, algo: null });
      assert.equal(opt.pools[1]?.use_subscribe, false);
    }
  });

  testRows("late fixed algorithm options retain the normal positional handshake", [ "kawpow", "CUCKAROO", "pearlhash" ], (algo) => {
    const opt = parseMiningArgs([ "pool.example:3333", "wallet", "--job.dev", "gpu1", "--job.algo", algo ]);
    assert.equal(opt.job.algo, normalizeAlgoName(algo));
    assert.equal(opt.pools[1]?.use_subscribe, true);
  });

  testRows("fixed job JSON retains normal pool defaults", [ "pool.example", "mom.moneroocean.stream" ], (host) => {
    const opt = parseMiningArgs([ host + ":3333", "wallet", "--job", JSON.stringify({ algo: "kawpow", dev: "gpu1" }) ]);
    assert.equal(opt.pools[1]?.use_subscribe, opts.pool_create(host, 3333, false, "wallet", "").use_subscribe);
  });

  test("automatic job JSON records the same concrete device restriction", () => {
    const opt = parseJob({ dev: "gpu2^2" });
    assert.equal(opt.job.dev_request, "gpu2^2");
    assert.equal(opt.pools[1]?.use_subscribe, false);
  });

  test("fixed Gulf jobs default to JSON login only for the exact host", () => {
    const gulf = "gulf.moneroocean.stream";
    for (const [ host, expected ] of [
      [ gulf, false ], [ gulf.toUpperCase(), false ], [ "Gulf.MoneroOcean.Stream.", false ],
      [ "evil." + gulf, true ], [ gulf + ".evil", true ], [ gulf + "..", true ], [ "other.moneroocean.stream", true ],
    ]) {
      const opt = parseMiningArgs([ host + ":20001tls", "wallet", "--job.algo", "kawpow" ]);
      assert.equal(opt.pools[opt.pool_ids.primary].use_subscribe, expected, host);
    }
    const help = spawnSync(process.execPath, [ path.join(__dirname, "..", "..", "mom.js"), "--help" ], {
      encoding: "utf8",
    });
    assert.equal(help.status, 0);
    assert.match(help.stdout, /gulf\.moneroocean\.stream/);
    assert.doesNotMatch(help.stdout, /mom\.moneroocean\.stream/i);
  });

  test("Gulf config and --add.pool entries honor explicit subscribe overrides", () => {
    const gulf = { url: "GULF.MONEROOCEAN.STREAM.", port: 20001, is_tls: true, login: "wallet" };
    const override = { ...gulf, use_subscribe: true };
    const opt = parseMiningArgs([ "saved.json", "--job.algo", "kawpow", "--add.pool", JSON.stringify(override) ], {
      pools: [ gulf, override ], pool_ids: { primary: 0, donate: null },
    });
    assert.deepEqual(opt.pools.map((p) => p.use_subscribe), [ false, true, true ]);
  });

  test("automatic primary inference does not change backup or donation handshakes", () => {
    const opt = parseSwitching(
      "--job.dev", "gpu1",
      "--add.pool", JSON.stringify({ url: "backup.example", port: 4444, login: "backup", use_subscribe: true }),
      "--add.pool", JSON.stringify({ url: "other.example", port: 5555, login: "backup", use_subscribe: false }),
    );
    assert.deepEqual(opt.pools.slice(1).map((p) => p.use_subscribe), [ false, true, false ]);
    assert.deepEqual(opt.pools[0], opts.create_default_opts().pools[0]);
  });

  testRows("automatic config mining preserves explicit and default JSON pool handshakes", [ undefined, true, false ], (use_subscribe) => {
    const pool = walletPool(3333, use_subscribe === undefined ? {} : { use_subscribe });
    const opt = parseMiningArgs([ "saved.json", "--job.dev", "gpu1" ], primaryConfig(pool));
    assert.equal(opt.pools[0]?.use_subscribe, use_subscribe ?? true);
    assert.equal(opt.job.dev_request, "gpu1");
  });

  testRows("fixed config mining keeps its explicit handshake independent of algorithm", [ true, false ], (use_subscribe) => {
    const opt = parseMiningArgs([ "saved.json" ], {
      ...primaryConfig(walletPool(3333, { use_subscribe })), job: { algo: "kawpow", dev: "gpu1" },
    });
    assert.equal(opt.job.algo, "kawpow");
    assert.equal(opt.pools[0]?.use_subscribe, use_subscribe);
  });

  optionTest("direct device options reject malformed lists before startup", () => {
    for (const dev of [ "", "gpu", "gpu1x", "gpu1024", "cpu^0", "gpu1,,gpu2", "gpu1^1025", "gpu1*[constructor=1]" ]) {
      assert.throws(() => parseSwitching("--job.dev", dev), /invalid dev value/);
    }
  });

  optionTest("JSON device requests reject malformed values and reserved fields", () => {
    assertThrowsEach(dev => parseJob({ dev }), [ null, {}, [], 1, "gpu", "gpu1x", "cpu^0" ], /invalid dev value/);
    for (const field of [ "__proto__", "constructor", "prototype", "dev_request" ]) {
      assert.throws(() => parseJob({ dev: "gpu1", [field]: "gpu2" }), /unsupported field/);
    }
    assert.equal(Object.hasOwn(Object.prototype, "dev_request"), false);
  });

  optionTest("dotted and JSON job options share the same field validation", () => {
    for (const [ field, value, message ] of [
      [ "backend", "bogus", /Option --job\.backend Invalid GPU backend: bogus/ ],
      [ "height", "1.5", /Option --job\.height param must be a safe integer: 1\.5/ ],
    ]) {
      assertRows([[ "--job." + field, value ], [ "--job", JSON.stringify({ [field]: value }) ]], (args) =>
        assert.throws(() => parseSwitching(...args), message));
    }
  });

  optionTest("JSON job dev tuning is checked against the normalized algorithm", () => {
    const dev = "gpu0*[workgroup=128]";
    for (const algo of [ "KawPow", "kawpow1" ]) { assert.equal(parseJob({ algo, dev }).job.dev_request, dev); }
    assert.throws(() => parseJob({ algo: "rx/0", dev }), /not supported for rx\/0/);
  });

  testRows("device tuning grammar remains independent of option order", [
    [ "--job.dev", "gpu1*[workgroup=128]^2", "--job.algo", "kawpow" ],
    [ "--job.algo", "kawpow", "--job.dev", "gpu1*[workgroup=128]^2" ],
  ], (options) => assert.equal(parseMiningArgs([ "pool.example:3333", "wallet", ...options ]).job.dev_request, "gpu1*[workgroup=128]^2"));

  test("saved auto config retains only the explicit device selection from the job", () => {
    const opt = parseSwitching("--job.dev", "gpu2^2");
    Object.assign(opt.job, { height: 123, nonce: 456, backend: "sycl" });
    const saved = opts.saved_config(opt);
    assert.deepEqual(saved.job, { dev: "gpu2^2" });
    assert.equal(Object.hasOwn(saved, "save_config"), false);
  });

  test("saved auto config reload restores both device intent and the login handshake", () => {
    const original = parseSwitching("--job.dev", "gpu1,gpu2^2");
    const loaded = parseMiningArgs([ "saved.json" ], JSON.parse(JSON.stringify(opts.saved_config(original))));
    assertFields(loaded.job, { algo: null, dev_request: "gpu1,gpu2^2" });
    assert.equal(loaded.pools[loaded.pool_ids.primary ?? -1]?.use_subscribe, false);
  });

  test("default and fixed saved configs retain legacy job omission", () => {
    assert.equal(Object.hasOwn(opts.saved_config(opts.create_default_opts()), "job"), false);
    const fixed = parseMiningArgs([ "pool.example:3333", "wallet", "--job.algo", "kawpow", "--job.dev", "gpu1" ]);
    assert.equal(Object.hasOwn(opts.saved_config(fixed), "job"), false);
  });

  test("device help describes automatic mining restriction without a new selector", () => {
    const help = opts.opt_help.job.fields.dev[1];
    assert.ok(typeof help === "string");
    assertMatches(help, [ /mine auto mode.*restrict switching/, /gpu<N>/ ]);
  });
});

// A `mine` run whose stdin is the opt-in benchmark control pipe.
const loadControlMine = (options) => loadMinerWithStubs({
  stdin: new PassThrough(),
  argv: [ "node", "mom.js", "mine", "pool.example:1", "user", "--bench_algo_params", "0" ],
  env: { MOM_BENCHMARK_CONTROL_STDIN: "1", MOM_SKIP_MSR: "1" }, algoParams: {}, ...options,
});

const normalMine = { MOM_BENCHMARK_CONTROL_STDIN: undefined, MOM_SKIP_MSR: "1" };
const worker = (state) => ({ worker: Object.assign(new EventEmitter(), { exitCode: null, signalCode: null }, state) });

// Observe the scheduled exit only after pending core, worker or share callbacks have run.
async function checkExits(miner, codes, turns = 2) {
  await flushImmediate(turns);
  assert.deepEqual(miner.exitCodes, codes);
}

describe("CLI lifecycle and runtime boundaries", () => {
  test("--help identifies MoM and retains its application copyright", () => {
    const result = runNode([ "mom.js", "--help" ], { env: { ...process.env, MOM_COMMAND: "./mom" }});
    assert.equal(result.error, undefined);
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stderr, "");
    const banner = result.stdout.split("\n").slice(0, 4).join("\n");
    assertMatches(banner, [ /^# MoM CPU\/GPU miner v/m, /Copyright \(c\) 2023-2026 MoneroOcean\. GNU GPLv3\./ ]);
    assert.doesNotMatch(banner, /Node\.js\/SYCL based/);
  });

  test("help lists public options that have no default value and works unbound", () => {
    const result = runNode([ "-e", "const { print_help } = require('./opts'); print_help()" ]);
    assert.equal(result.status, 0, result.stderr);
    assert.match(result.stdout, /^ {2}--job\.algo: +algo name of the job \(only used with "mine" directive\)$/m);
    assertMatches(result.stdout, [ /^ {2}protocol: +pool protocol override/m, /^ {2}perf: +local algo hashrate/m ]);
    assert.doesNotMatch(result.stdout, /_socket|null by default/);
  });

  test("mine mode closes through the opt-in control pipe", async () => {
    const miner = await loadControlMine(), { stdin } = miner.process;
    assert.equal(stdin.listenerCount("data"), 1);
    assert.deepEqual(miner.poolConnects, [ 0 ]);

    stdin.write("close\n");
    await flushImmediate(1);
    assert.equal(stdin.destroyed, true);
    assertShutdown(miner, 0, [ null ], []);

    miner.coreEvents.emit("close");
    await checkExits(miner, [ 0 ]);
  });

  for (const [ name, input, closes ] of [
    [ "ignores other complete commands", "status\n", false ],
    [ "closes on an unterminated line beyond its bound", "x".repeat(65), true ],
    [ "closes on a terminated line beyond its bound", "x".repeat(65) + "\n", true ],
  ]) {
    test(`mine control pipe ${name}`, async () => {
      const miner = await loadControlMine(), { stdin } = miner.process;
      stdin.write(input);
      await flushImmediate(1);
      assert.equal(stdin.destroyed, closes);
      assert.deepEqual(miner.workerCloseDeadlines, closes ? [ null ] : []);
    });
  }

  test("controlled mine waits for the core and live workers before exiting", async () => {
    const closeWorkerTargets = [ worker({ killed: true }), worker() ];
    const [{ worker: subprocess }, { worker: second }] = closeWorkerTargets;
    const miner = await loadControlMine({ closeWorkerTargets });
    subprocess.once("close", (code) => { if (code !== 0) { miner.process.exitCode = 1; } });

    miner.process.stdin.end("close\n");
    await checkExits(miner, [], 1);
    assert.deepEqual(miner.workerCloseDeadlines, [ null ]);
    miner.coreEvents.emit("close");
    await checkExits(miner, [], 1);
    subprocess.killed = false; subprocess.exitCode = 7; subprocess.emit("close", 7, null);
    await checkExits(miner, [], 1);
    second.exitCode = 0; second.emit("close", 0, null);
    await checkExits(miner, [ 1 ]);
  });

  test("controlled mine drains the final share acknowledgements after native close", async () => {
    const { promise, resolve } = Promise.withResolvers();
    let drains = 0;
    const miner = await loadControlMine({ waitForPendingShares: () => { ++drains; return promise; } });
    miner.process.stdin.end("close\n");
    await flushImmediate(2);
    assert.equal(drains, 0);
    miner.coreEvents.emit("close");
    await flushImmediate(2);
    assert.equal(drains, 1);
    assert.deepEqual(miner.exitCodes, []);
    resolve();
    await checkExits(miner, [ 0 ]);
  });

  test("controlled mine handles already-closed core and workers", async () => {
    const closeWorkerTargets = [ worker({ exitCode: 0, killed: false }), worker({ signalCode: "SIGKILL" }) ];
    const miner = await loadControlMine({ closeWorkerTargets });
    miner.coreEvents.emit("close");
    miner.process.stdin.end("close\n");
    await flushImmediate(2);
    assertShutdown(miner, 0, [ null ], [ 0 ]);
  });

  test("controlled mine preserves runtime error status until natural close", async () => {
    const miner = await loadControlMine({ deferCoreResponses: true });
    miner.messageHandler(workerError("runtime error", { fatal: true }));
    assertShutdown(miner, 1, [ null ], []);
    miner.coreEvents.emit("close");
    await checkExits(miner, [ 1 ]);
    miner.process.stdin.end();
  });

  test("mine logs late compute-core errors instead of crashing", async () => {
    const miner = await loadControlMine({ env: { MOM_SKIP_MSR: "1" }});
    assert.deepEqual(miner.poolConnects, [ 0 ]);
    miner.coreEvents.emit("error", { message: "Can't write MSR register" });
    assert.deepEqual(miner.loggedErrors, [ "Compute core error: Can't write MSR register" ]);
  });

  test("ordinary mine runtime errors retain the forced worker deadline", async () => {
    const miner = await loadControlMine({ env: normalMine, deferCoreResponses: true });
    const error = workerError("runtime error", { fatal: true });
    miner.messageHandler(error);
    miner.messageHandler(error);
    await flushImmediate(1);
    assertShutdown(miner, 1, [ 3000 ], [ 1 ]);
  });

  test("ordinary mine mode does not install the opt-in control pipe", async () => {
    const miner = await loadControlMine({ env: normalMine }), { stdin } = miner.process;
    assert.equal(stdin.listenerCount("data"), 0);
    stdin.end("close\n");
    await flushImmediate(1);
    assertShutdown(miner, null, []);
  });

  testCliRejection("CLI rejects inherited object keys as directives",
    [ "toString" ], /Unknown directive toString/, { noStartup: false });

  const useMsrTuning = (platform, env) => environment({ process: { platform, env }}).useMsrTuning();

  test("MSR tuning can be disabled for portable deployment tests", () => {
    assert.equal(useMsrTuning("linux", { MOM_SKIP_MSR: "1" }), false);
    assert.equal(useMsrTuning("linux", {}), true);
  });

  testRows("Windows always leaves MSR tuning disabled", [{}, { MOM_SKIP_MSR: "0" }, { MOM_SKIP_MSR: "1" }],
    (env) => assert.equal(useMsrTuning("win32", env), false, `MOM_SKIP_MSR=${env.MOM_SKIP_MSR ?? "unset"}`));

  test("CPU discovery falls back when proc or sysfs is inaccessible", () => {
    const cpu = { model: "", speed: 0, times: { user: 0, nice: 0, sys: 0, idle: 0, irq: 0 }};
    const cpus = [ cpu, cpu, cpu ];
    const denied = () => { throw Object.assign(new Error("denied"), { code: "EACCES" }); };
    const env = environment({
      os: { cpus: () => cpus }, process: { platform: "linux", env: {}},
      fs: {
        existsSync: () => true,
        readFileSync: (file) => file === "/proc/cpuinfo" ? "processor: 0\nprocessor: 1\n" : denied(),
        readdirSync: denied,
      },
    });
    assert.deepEqual(env.detectCpu(), { cpu_sockets: 1, cpu_threads: 3, cpu_l3cache: 0 });
  });

  test("correctness mode blocks real pool sockets", (t) => {
    const previousOpt = testGlobal.opt;
    testGlobal.opt = mockPoolOptions({ pool_time: { connect_throttle: 0 }});
    t.after(() => { testGlobal.opt = previousOpt; });
    withEnv({ MOM_TEST_NO_POOL_NETWORK: "1" }, () => {
      assert.throws(() => pool.connect_pool_throttle(0, unexpectedPoolJob),
        /Pool network access is disabled during mom correctness tests/);
    });
  });

  test("ROCr signal-pool shutdown warning is hidden without losing worker stderr", () => {
    let filtered = diagnostics.filterWorkerStderr("", "Warning: Resource leak detected by SharedSignalPool, 51");
    assert.equal(filtered.visible, "");
    filtered = diagnostics.filterWorkerStderr(filtered.pending, "9 Signals leaked.\nreal warning\n");
    assert.deepEqual(filtered, { pending: "", visible: "real warning\n" });
    assert.deepEqual(diagnostics.filterWorkerStderr("", "partial diagnostic", true), { pending: "", visible: "partial diagnostic" });
    const longLine = "x".repeat(128 * 1024);
    filtered = diagnostics.filterWorkerStderr("", longLine);
    assert.ok(filtered.pending.length < longLine.length);
    assert.equal(filtered.visible + filtered.pending, longLine);
  });

  test("known colored AdaptiveCpp advisories are hidden without hiding errors or unfamiliar warnings", () => {
    const bufferWarning = "\u001b[;35m[AdaptiveCpp Warning] \u001b[0mThis application uses SYCL buffers; the SYCL " +
      "buffer-accessor model is well-known to introduce unnecessary overheads. Please consider " +
      "migrating to the SYCL2020 USM model, in particular device USM (sycl::malloc_device) combined " +
      "with in-order queues for more performance. See the AdaptiveCpp performance guide for more information: \n" +
      "https://github.com/AdaptiveCpp/AdaptiveCpp/blob/develop/doc/performance.md\n";
    const jitWarning = "\u001b[;35m[AdaptiveCpp Warning] \u001b[0mkernel_cache: This application run has " +
      "resulted in new binaries being JIT-compiled. This indicates that the runtime optimization process " +
      "has not yet reached peak performance. You may want to run the application again until this warning " +
      "no longer appears to achieve optimal performance.\n";
    const unfamiliarWarning = "[AdaptiveCpp Warning] kernel_cache: cache directory is read-only.\n";
    const ptxFallback = "'+ptx88' is not a recognized feature for this target (ignoring feature)\n";
    const otherTargetWarning = "'+ptx90' is not a recognized feature for this target (ignoring feature)\n";
    const filtered = diagnostics.filterWorkerStderr("",
      bufferWarning + jitWarning + ptxFallback + unfamiliarWarning + otherTargetWarning + "real error\n");
    assert.deepEqual(filtered, { pending: "", visible: unfamiliarWarning + otherTargetWarning + "real error\n" });
  });

  test("Windows HIP loader path chatter is hidden without hiding normal stdout", () => {
    assert.equal(diagnostics.filterWorkerStdoutLine("HIP Library Path: C:\\WINDOWS\\SYSTEM32\\amdhip64_7.dll"), "");
    assert.equal(diagnostics.filterWorkerStdoutLine("HIP Library Path failed"), "HIP Library Path failed");
    assert.equal(diagnostics.filterWorkerStdoutLine("normal output"), "normal output");
  });

  minerTest("control-core shutdown preserves a failing process status", (miner) => {
    miner.process.exitCode = 1;
    miner.coreEvents.emit("close");
    assert.equal(miner.process.exitCode, 1);
  });

  test("worker processes load only the compute-core boundary", () => {
    const script = `
      const helper = require("./helper.js");
      let calls = 0;
      helper.cluster_process = () => { calls += 1; return true; };
      require("./mom.js");
      if (calls !== 1) { throw new Error("cluster_process calls=" + calls); }
      const forbidden = ["./opts.js", "./pool.js", "./compiler-policy.js", "./miner/cli.js"];
      const loaded = forbidden.filter((id) => require.cache[require.resolve(id)]);
      if (loaded.length) { throw new Error("controller modules loaded: " + loaded.join(",")); }
      process.stdout.write("cluster-boundary-ok");`;
    const result = runNode([ "-e", script ]);
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stdout, "cluster-boundary-ok");
  });
});

describe("Configuration persistence and credential redaction", () => {
  test("saved config omits job without mutating live options", () => {
    const opt = opts.create_default_opts();
    opt.job.algo = "rx/0"; opt.job.dev = "cpu";
    const poolConfig = opts.pool_create("pool.example", 443, false, "", "");
    poolConfig.socket = Object.assign(new s.events.EventEmitter(), {
      destroyed: false, destroy() { this.destroyed = true; }, write() { return true; },
    });
    poolConfig.last_job = { job_id: "transient" };
    poolConfig.good_shares = 2;
    opt.pools = [ poolConfig ];
    opt.pool_ids = { active: 0, primary: 0, donate: null };

    const saved = opts.saved_config(opt);
    const savedPool = saved.pools[0];
    assert.ok(savedPool);
    assertFields(savedPool, { url: "pool.example", port: 443 });
    for (const key of [ "socket", "last_job", "good_shares" ]) { assert.equal(Object.hasOwn(savedPool, key), false); }
    assert.equal(Object.hasOwn(saved, "job"), false);
    assert.equal(Object.hasOwn(saved, "save_config"), false);
    assert.equal(Object.hasOwn(saved.pool_ids, "active"), false);
    assert.equal(opt.job.algo, "rx/0"); assert.equal(opt.job.dev, "cpu");
    assert.equal(opt.pools[0]?.last_job?.job_id, "transient");
  });

  test("debug options redact pool credentials without mutating live options", () => {
    const opt = opts.create_default_opts();
    opt.pools = [ opts.pool_create("pool.example", 443, false, "wallet", "secret") ];
    const redacted = opts.redacted_options(opt);
    assertFields(redacted.pools[0], { login: "<redacted>", pass: "<redacted>" });
    assertFields(opt.pools[0], { login: "wallet", pass: "secret" });
  });

  test("compute-core debug messages redact nested credentials without changing messages", (t) => {
    const nativePath = path.join(plainTempDir(t, "mom-compute-message-"), "fake-native.js");
    fs.writeFileSync(nativePath, [
      "class FakeWorker {",
      "  constructor(onMessage) { this.onMessage = onMessage; module.exports.worker = this; }",
      "  sendToCpp(name, payload) { module.exports.sent = {name, payload}; }",
      "}",
      "module.exports = {AsyncWorker: FakeWorker};",
    ].join("\n"));
    const logs = [];
    t.mock.method(helper, "log3", (message) => logs.push(message));
    withEnv({ MOM_NATIVE_PATH: nativePath }, () => {
      const native = require(nativePath), core = helper.create_core();
      const outgoing = {
        plain_proof: "raw-proof", worker_id: "worker-secret", login: "login-secret", pass: "pass-secret",
        wallet: "wallet-secret", visible: "visible-outgoing",
        nested: [{ plain_proof: "nested-proof", visible: "visible-nested" }],
      };
      const outgoingSnapshot = structuredClone(outgoing);
      core.emit_to("job", outgoing);
      const sent = native.sent;

      const incoming = {
        plain_proof: "incoming-proof",
        auth: {
          worker_id: "incoming-worker", login: "incoming-login", pass: "incoming-pass", wallet: "incoming-wallet",
        },
        visible: "visible-incoming",
      };
      const incomingSnapshot = structuredClone(incoming);
      let delivered;
      core.from.once("result", (value) => { delivered = value; });
      native.worker.onMessage("result", incoming);
      core.emit_to("undefined");
      const circular = { visible: "circular-visible" };
      circular["self"] = circular;
      native.worker.onMessage("circular", circular);

      const text = logs.join("\n");
      assertIncludes(text, [], [
        "raw-proof", "worker-secret", "login-secret", "pass-secret", "wallet-secret", "nested-proof",
        "incoming-proof", "incoming-worker", "incoming-login", "incoming-pass", "incoming-wallet",
      ]);
      assertMatches(text, [
        /"visible":"visible-outgoing"/, /"visible":"visible-incoming"/,
        /message: undefined/, /<unprintable compute message>/,
      ]);
      assert.deepEqual(outgoing, outgoingSnapshot);
      assert.deepEqual(incoming, incomingSnapshot);
      assert.strictEqual(delivered, incoming);
      assert.equal(sent.payload.plain_proof, "raw-proof");
    });
  });

  test("saved credential-bearing config is written with private permissions", async (t) => {
    const filename = path.join(plainTempDir(t, "mom-save-config-"), "config.json");
    await loadMinerWithStubs({ argv: [
      "node", "mom.js", "mine", "pool.example:443tls", "wallet", "secret",
      "--bench_algo_params", "0", "--save_config", filename,
    ]});
    const saved = JSON.parse(fs.readFileSync(filename, "utf8"));
    assertFields(saved.pools[1], { login: "wallet", pass: "secret" });
    if (process.platform !== "win32") { assert.equal(fs.statSync(filename).mode & 0o777, 0o600); }
  });

  test("saved config round-trips through the validated JSON loader", () => {
    const original = parseOption("job.dev", "cpu", optionsWithValidPool());
    Object.assign(original.pools[0], { protocol: "conflux", use_subscribe: false });
    original.default_msrs = { "0x1a4": { value: "0xf", mask: "0xffffffffffffffff" }};
    original.algo_params = { nexapow: { dev: "gpu1", perf: 123, backend: "auto", tuning: { intensity: 128 }}};

    const saved = opts.saved_config(original);
    assert.deepEqual(saved.job, { dev: "cpu" });
    assert.equal("active" in saved.pool_ids, false);

    const loaded = applyConfig(JSON.parse(JSON.stringify(saved)));
    assertFields(loaded.job, { dev: "cpu", dev_request: "cpu" });
    assert.deepEqual(loaded.pools[0], {
      url: "pool.example", port: 443, is_tls: true, protocol: "conflux", tls_verify: false, tls_fingerprint: "",
      is_nicehash: false, is_keepalive: true, use_subscribe: false, worker: "",
      login: "wallet", pass: "worker", pearlhash_target_format: "base",
    });
    assert.deepEqual(loaded.pool_ids, { active: 0, primary: 0, donate: null });
    assertFields(loaded, { default_msrs: original.default_msrs, algo_params: original.algo_params });
  });

  test("config rejects a pool serving as both primary and donation target", (t) => {
    rejectConfigFile(t, { pools: [ walletPool(443) ], pool_ids: { primary: 0, donate: 0 }},
      /primary and pool_ids\.donate must select different pools/);
  });

  test("config pools without a donation choice keep every user pool", () => {
    const opt = applyConfig({
      pools: [{ url: "a.example", port: 1, login: "wallet-a" }, { url: "b.example", port: 2, login: "wallet-b" }],
      pool_ids: { primary: 1 },
    });
    assert.deepEqual(opt.pools.map((p) => p.url), [ "a.example", "b.example", "mom.moneroocean.stream" ]);
    assert.deepEqual(opt.pool_ids, { active: 0, primary: 1, donate: 2 });
  });
});

describe("Configuration and numeric input validation", () => {
  test("config files reject unknown and prototype-mutating fields", (t) => {
    const valid = primaryConfig(walletPool(443));
    const error = /(Invalid config: .*|Option --.* has unsupported field)/;
    for (const extra of [
      { surprise: true }, { pool_time: { typo: 1 }}, { algo_params: { ["__proto__"]: { dev: "gpu1" }}},
    ]) {
      const result = rejectConfigFile(t, { ...valid, ...extra }, error);
      assert.doesNotMatch(result.stderr, /TypeError|Cannot convert undefined or null/);
    }
  });

  plainDirectoryTest("JSON config loading never executes JavaScript", "mom-config-code-test-", (directory) => {
    const config = path.join(directory, "config.json"), marker = path.join(directory, "executed");
    fs.writeFileSync(config, `require("node:fs").writeFileSync(${JSON.stringify(marker)}, "bad"); module.exports = {};`);
    assertCliRejected([ "mine", config ], /Can't load config file/, { noStartup: false });
    assert.equal(fs.existsSync(marker), false);
  });

  test("config file detection requires a .json extension", () => {
    assert.equal(opts.is_config_file("config.json"), true);
    assert.equal(opts.is_config_file("CONFIG.JSON"), true);
    assert.equal(opts.is_config_file("pooljson"), false);
    assert.equal(opts.is_config_file("config-json"), false);
  });

  test("default options do not share array or map references", () => {
    const one = opts.create_default_opts(), two = opts.create_default_opts();
    one.pools[0].url = "changed";
    one.pools[0].job_state.extra_nonce = "1234";
    one.algo_params.rx = { dev: "gpu0" };
    one.job.dev = "gpu0";
    assert.equal(two.pools[0].url, "mom.moneroocean.stream");
    assert.deepEqual(two.pools[0].job_state, {});
    assert.deepEqual(two.algo_params, {});
    assert.equal(two.job.dev, "cpu");
  });

  test("internal pool defaults give each pool its own fresh job state", () => {
    const first = opts.pool_create("primary.example", 1, false, "wallet", "");
    const second = opts.pool_create("backup.example", 2, false, "wallet", "");
    first.job_state.extra_nonce = "1234";
    opts.set_internal_opts({ pools: [ first, second ]});
    assert.deepEqual(first.job_state, {});
    first.job_state.extra_nonce = "abcd";
    assert.deepEqual(second.job_state, {});
  });

  testCliRejection("unparsed CLI options fail before runtime startup",
    [ "bench", "rx/0", "--definitely-bad-option" ], /Unparsed option: --definitely-bad-option/);

  testCliRejection("JSON options reject non-object values cleanly",
    [ "bench", "rx/0", "--job", "null" ], /JSON param must be an object/, { noTypeError: true });

  testRows("job JSON rejects non-string hex and text fields",
    [[ "blob_hex", 1 ], [ "seed_hex", null ], [ "target", false ], [ "nicehash_mask", {}]],
    ([ field, value ]) => assertCliRejected([ "bench", "rx/0", "--job", JSON.stringify({ [field]: value }) ],
      new RegExp("invalid " + field + " value"), { label: field, noTypeError: true }));

  testCliRejection("numeric CLI options reject non-numeric values",
    [ "bench", "rx/0", "--log_level", "nope" ], /param must be a number/);

  testCliRejection("numeric JSON option fields reject non-numeric values",
    [ "bench", "rx/0", "--pool_time", JSON.stringify({ stats: true }) ], /pool_time\.stats param must be a number/);

  testCliRejection("numeric option values reject negatives",
    [ "bench", "rx/0", "--pool_time", JSON.stringify({ stats: -1 }) ], /pool_time\.stats param must be non-negative/);

  test("numeric option strings require plain decimal syntax", () => {
    const opt = parseOption("log_level", "2");
    assert.equal(opt.log_level, 2);
    assertRows([ "12", "0.5" ], (stats) =>
      assert.equal(parseOption("pool_time", { stats }, opt).pool_time.stats, Number(stats)));
    assertRows([ "1e2", "0x10", "+1", " 1", "1 " ], (value) =>
      assertCliRejected([ "bench", "rx/0", "--log_level", value ], /param must be a number/, { label: "CLI log_level=" + JSON.stringify(value) }));
  });

  optionTest("pool timers reject hot-loop values and delays beyond the Node timer limit", () => {
    const timers = [ "stats", "primary_reconnect", "first_job_wait", "donate_interval", "donate_length", "keepalive" ];
    assertRows(timers, (timer) =>
      assert.throws(() => parseOption("pool_time." + timer, "0"), /param must be positive/, timer));
    assert.throws(() => parseOption("pool_time.keepalive", "-0"), /param must be positive/);
    const immediate = parseOption("pool_time.connect_throttle", "0");
    parseOption("pool_time.close_wait", "0", immediate);
    assertFields(immediate.pool_time, { connect_throttle: 0, close_wait: 0 });

    const bounded = parseOption("pool_time.stats", "2147483.647");
    assert.equal(bounded.pool_time.stats, 2147483.647);
    assert.throws(() => opts.parse_opt(bounded, "--pool_time.stats", "2147483.648"), /maximum timer delay/);
    assert.throws(() => opts.parse_opt(bounded, "--pool_time", JSON.stringify({ donate_length: 0 })),
      /pool_time\.donate_length param must be positive/);
  });
});

describe("Bounded options, devices, and pool endpoints", () => {
  const numericBounds = { log_level: 3, bench_algo_params: 2, gpu_tune: 1 };

  testRows("bounded numeric options accept every documented CLI and saved-config value", () => Object.entries(numericBounds),
    ([ name, maximum ]) => {
      for (let value = 0; value <= maximum; ++value) {
        assert.equal(parseOption(name, String(value))[name], value, `CLI ${name}=${value}`);
        const original = optionsWithValidPool(), loaded = optionsWithValidPool();
        original[name] = value;
        opts.apply_config(loaded, opts.saved_config(original));
        assert.equal(loaded[name], value, `saved config ${name}=${value}`);
      }
    });

  test("bounded numeric options reject invalid CLI and saved-config values", (t) => {
    for (const [ name, maximum ] of Object.entries(numericBounds)) {
      const aboveMax = [ maximum + 1, new RegExp(`param must be at most ${maximum}`) ];
      for (const [ value, message ] of [ ...boundedNumberCases(maximum === 1 ? 0.5 : 1.5), aboveMax ]) {
        const label = `${name}=${value}`;
        assertCliRejected([ "bench", "rx/0", "--" + name, String(value) ], message, { label: "CLI " + label });
        const config = { ...primaryConfig(walletPool(443)), [name]: value };
        rejectConfigFile(t, config, message, { label: "saved config " + label });
      }
    }
  });

  optionTest("PearlHash JSON options and config accept only certificates V3 and V4", () => {
    const error = /only supports PearlHash certificate version 3 or 4/;
    const fromConfig = (job) => applyConfig({ job }, optionsWithValidPool()).job;
    const fromCli = (job) => parseOption("job", job).job;
    for (const parse of [ fromCli, fromConfig ]) {
      assert.equal(parse({}).pearlhash_cert_version, undefined);
      assertRows([ 0, 1, 2, 5 ], (version) =>
        assert.throws(() => parse({ pearlhash_cert_version: version }), error));
    }
    assert.equal(fromCli({ pearlhash_cert_version: 4 }).pearlhash_cert_version, 4);
  });

  testCliRejection("JSON dev options reject invalid device specs",
    [ "bench", "rx/0", "--job", JSON.stringify({ dev: "cpu^0" }) ], /invalid dev value: cpu\^0/);

  testCliRejection("JSON dev options reject non-numeric GPU suffixes",
    [ "bench", "cn/gpu", "--job", JSON.stringify({ dev: "gpu1x*1280" }), "--pool_time", JSON.stringify({ stats: -1 }) ],
    /invalid dev value: gpu1x\*1280/, { noStartup: false });

  testCliRejection("mine pool URI rejects out-of-range ports",
    [ "mine", "pool.example:70000", "user" ], /Wrong pool port: 70000/);

  test("mine pool URI accepts bracketed IPv6 and rejects malformed endpoints", async () => {
    const miner = await loadMinerWithStubs({ argv: [
      "node", "mom.js", "mine", "[2001:db8::1]:3333tls", "wallet", "--bench_algo_params", "0",
    ]});
    const p = miner.global.opt.pools[miner.global.opt.pool_ids.primary];
    assert.ok(p);
    assert.deepEqual([ p.url, p.port, p.is_tls ], [ "2001:db8::1", 3333, true ]);
    assertRows([ "2001:db8::1:3333", "[2001:db8::1:3333" ], (uri) =>
      assertCliRejected([ "mine", uri, "wallet", "--bench_algo_params", "0" ], /Wrong pool URI/, { label: uri, noStartup: false }));
  });

  const pearlPool = (pearlhash_target_format) => ({
    url: "pool.example", port: 1234, login: "user", pearlhash_target_format,
  });
  testCliRejection("JSON pool options reject an unknown PearlHash target format",
    [ "bench", "rx/0", "--add.pool", JSON.stringify(pearlPool("guess")) ],
    /pearlhash_target_format must be base or jackpot/);

  testRows("JSON pool options retain both supported PearlHash target formats", [ "base", "jackpot" ],
    (format) => assert.equal(parseOption("add.pool", pearlPool(format)).pools.at(-1)?.pearlhash_target_format, format));

  testCliRejection("JSON pool options reject invalid ports",
    [ "bench", "rx/0", "--add.pool", JSON.stringify({ url: "pool.example", port: true, login: "user" }) ],
    /invalid pool port/);

  testCliRejection("JSON algo params reject invalid perf values",
    [ "bench", "rx/0", "--new.algo_param.rx/0", JSON.stringify({ perf: true }) ], /invalid perf value: true/);

  testCliRejection("JSON algo params reject unknown GPU backends",
    [ "bench", "pearlhash", "--new.algo_param.pearlhash", JSON.stringify({ dev: "gpu1", backend: "unknown" }) ],
    /Invalid GPU backend: unknown/);
});

const nvidiaEnv = (capability = "12.0") => ({ MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: capability });

describe("Algorithm parameters and GPU tuning", () => {
  test("algorithm and job options share backend normalization", () => {
    for (const [ backend, expected ] of [[ null, "auto" ], [ "", "auto" ], [ "SYCL-OPENCL", "sycl-opencl" ]]) {
      const opt = parseOption("job", { backend });
      parseOption("new.algo_param.fishhash", { backend }, opt);
      assert.equal(opt.job.backend, expected);
      assert.equal(opt.algo_params["fishhash"]?.backend, expected);
    }
  });

  const param = (perf, tuning = {}) => ({ dev: "gpu1", perf, backend: "auto", tuning });
  test("CLI algo-param aliases use canonical map keys and tuning", () => {
    for (const [ canonical, names, tuning ] of [
      [ "c29", [ "c29", "cuckaroo", "CUCKAROO" ], {}],
      [ "kawpow", [ "kawpow", "kawpow1", "KAWPOW" ], { workgroup: 128 }],
    ]) {
      for (const name of names) {
        const expected = param(12.5, tuning);
        const { algo_params } = parseOption("new.algo_param." + name, expected);
        assert.deepEqual(Object.keys(algo_params), [ canonical ]);
        assert.deepEqual(algo_params[canonical], expected, name);
      }
    }
    const collision = parseOption("new.algo_param.cuckaroo", param(1));
    parseOption("new.algo_param.c29", param(2), collision);
    assert.deepEqual(Object.keys(collision.algo_params), [ "c29" ]);
    assert.equal(collision.algo_params.c29?.perf, 2);
  });

  test("config algo-param aliases save and round-trip canonical keys", () => {
    const original = optionsWithValidPool();
    opts.apply_config(original, { algo_params: {
      c29: param(1), cuckaroo: param(2), CUCKAROO: param(3),
      kawpow: param(4), kawpow1: param(5, { workgroup: 128 }), KAWPOW: param(6, { workgroup: 128 }),
    }});
    const checkAliases = ({ algo_params }) => {
      assert.deepEqual(Object.keys(algo_params), [ "c29", "kawpow" ]);
      assert.equal(algo_params.c29?.perf, 3);
      assert.equal(algo_params.kawpow?.perf, 6);
    };
    checkAliases(original);
    assert.deepEqual(original.algo_params.kawpow?.tuning, { workgroup: 128 });
    const saved = opts.saved_config(original);
    checkAliases(saved);
    const loaded = applyConfig(JSON.parse(JSON.stringify(saved)), optionsWithValidPool());
    assert.deepEqual(loaded.algo_params, original.algo_params);
  });

  test("algo-param normalization leaves MSR maps and ordinary options unchanged", () => {
    const opt = parseOption("new.default_msr.0x1A4", { value: "0xf" });
    assert.deepEqual(Object.keys(opt.default_msrs), [ "0x1A4" ]);
    assert.deepEqual(opt.default_msrs["0x1A4"], { value: "0xf", mask: "0xFFFFFFFFFFFFFFFF" });
    parseOption("job.algo", "CUCKAROO", opt);
    assert.equal(opt.job.algo, "CUCKAROO");
  });

  optionTest("algo-param aliases reject empty and normalized reserved map keys before template checks", () => {
    assert.throws(() => parseOption("new.algo_param.", { dev: "gpu1" }), /invalid algorithm name/);
    for (const [ name, value ] of [
      [ "new.algo_param.__PROTO__", {}], [ "new.algo_param.__PROTO__", { dev: "gpu1" }],
      [ "new.default_msr.__proto__", {}], [ "new.default_msr.constructor", { value: "0xf" }],
    ]) {
      const key = name.split(".").at(-1).toLowerCase();
      assert.throws(() => parseOption(name, value), new RegExp(`Invalid option map key: ${key}`), name);
    }
    assertRows([ "--pool", "--default_msr", "--algo_param" ], (flag) =>
      assert.equal(opts.parse_opt(opts.create_default_opts(), flag, '{"url":"x"}'), false, flag));
  });

  test("PearlHash CLI algo params preserve named matrix tuning controls", () => {
    const profile = { dev: "gpu1*8192", backend: "native", tuning: { m: 8192, n: 32768, k: 2048, rank: 128 }};
    const opt = parseOption("new.algo_param.pearlhash", profile);
    assert.deepEqual(opt.algo_params.pearlhash, { ...profile, perf: null });
  });

  testCliRejection("PearlHash tuning rejects removed top-level shape fields",
    [ "algos", "--new.algo_param.pearlhash", JSON.stringify({ dev: "gpu1*8192", m: 8192 }) ],
    /unsupported field: m/, { noStartup: false });

  test("algos CLI reports mocked parameters and exits successfully", async () => {
    const miner = await loadMinerWithStubs({ argv: [ "node", "mom.js", "algos" ], algoParams: { "rx/0": "cpu" }});
    await flushImmediate();
    assert.equal(miner.process.exitCode, 0);
    assert.equal(miner.createdCoreCount(), 1);
    assert.equal(miner.writtenStdout, 'MOM_ALGORITHMS {"rx/0":"cpu"}\n');
    assert.equal(miner.writtenStdout.includes("MOM_ALGO_PARAMS"), false);
  });

  test("removed algo_params CLI directive is rejected", () => {
    const result = assertCliRejected([ "algo_params" ], /Unknown directive algo_params/, { noStartup: false });
    assert.match(result.stdout, /algorithms/);
  });

  test("algo_params reports requested and resolved GPU backends without changing CPU specs", async () => {
    const miner = await loadMinerWithStubs({ env: { MOM_GPU_BACKEND: "amd" }});
    assert.ok(compilerPolicy.selection("pearlhash", "amd")?.pearlhashProfile);
    miner.global.opt.algo_params = {
      autolykos2: { dev: "gpu1*[intensity=8]", perf: null, backend: "auto", tuning: {}},
      pearlhash: { dev: "gpu1*8192", perf: null, backend: "sycl", tuning: {}},
      "rx/0": { dev: "cpu*8", perf: null, backend: "auto" },
    };
    assert.deepEqual(
      JSON.parse(JSON.stringify(miner.publicAlgoParams({
        autolykos2: "gpu1*[intensity=8]", pearlhash: "gpu1*[m=8192]", "rx/0": "cpu*8",
      }))),
      { autolykos2: "gpu1*[intensity=8]:auto[sycl-native]", pearlhash: "gpu1*[m=8192]:sycl", "rx/0": "cpu*8" },
    );
  });

  test("discovered GPU backend hints reject unknown backends", () => {
    const env = environment();
    assert.throws(() => env.addAlgoParams({
      "cn/gpu": "gpu1*[intensity=1536]", "@backend:cn/gpu": "invalid-backend",
    }), /Invalid GPU backend/);
  });

  plainDirectoryTest("direct source launch keeps per-algorithm compiler switching enabled", "mom-direct-policy-", async (root) => {
    const dpcpp = path.join(root, "dpcpp", "mom.node"), adaptiveCpp = path.join(root, "acpp-cuda", "mom.node");
    for (const file of [ dpcpp, adaptiveCpp ]) { fs.mkdirSync(path.dirname(file)); fs.writeFileSync(file, "test"); }
    const miner = await loadMinerWithStubs({ env: {
      ...nvidiaEnv(), MOM_NATIVE_DIR: root,
      MOM_NATIVE_PATH: "", MOM_NATIVE_PATH_LAUNCHER_DEFAULT: "",
    }});
    assertFields(miner.process.env, { MOM_NATIVE_PATH: dpcpp, MOM_NATIVE_PATH_LAUNCHER_DEFAULT: dpcpp });
    assert.equal(compilerPolicy.workerEnv("autolykos2", miner.process.env, "linux")["MOM_NATIVE_PATH"], adaptiveCpp);
  });

  test("packaged launch preserves the launcher's atomic control runtime", async () => {
    const launcherAddon = path.join(repoRoot, "libs", "acpp-cuda", "mom.node");
    const launcherLibraries = path.join(repoRoot, "libs", "acpp-cuda");
    const miner = await loadMinerWithStubs({ env: {
      ...nvidiaEnv(),
      MOM_NATIVE_PATH: launcherAddon, MOM_NATIVE_PATH_LAUNCHER_DEFAULT: launcherAddon, LD_LIBRARY_PATH: launcherLibraries,
    }});
    assertFields(miner.process.env, { MOM_NATIVE_PATH: launcherAddon, LD_LIBRARY_PATH: launcherLibraries });
  });

  test("PearlHash preserves device selection and compatible depths on the paired CUDA profiles", async () => {
    const backend = (platform, sm, devices) =>
      compilerPolicy.selection("pearlhash", "nvidia", platform, sm, devices)?.backend;
    for (const sm of [ 80, 120 ]) { assert.equal(backend("linux", sm), "native"); }
    for (const [ sm, m ] of [[ 86, 65536 ], [ 89, 16384 ]]) {
      assert.equal(backend("linux", 80, [ 80, sm ]), "auto");
      assert.equal(backend("win32", sm), "native");
      assert.equal(backend("linux", sm), "auto");
      if (process.platform !== "linux") { continue; }
      const profile = `gpu1*[m=${m};n=${4 * m};k=16384;rank=128]`;
      const miner = await loadBench("pearlhash", [ "--job.dev", "gpu1" ], {
        env: nvidiaEnv(String(sm)), algoParams: { pearlhash: profile },
      });
      assertFields(sentJob(miner, "bench"), { dev: profile, backend: "auto", pearlhash_k: 16384 });
      miner.global.opt.algo_params = { pearlhash: { dev: "gpu1*131072", perf: null, backend: "auto", tuning: {}}};
      const params = miner.publicAlgoParams({ pearlhash: profile });
      assert.equal(params.pearlhash, `gpu1*[m=131072;n=${4 * m};k=8192;rank=128]:auto`);
      for (const [ fixed, override ] of [[ true, "n=32768" ], [ false, "n=32768" ], [ false, "rank=1024" ]]) {
        const live = await loadMinerWithStubs({
          env: { ...nvidiaEnv(String(sm)), MOM_SKIP_MSR: "1" },
          argv: mineArgv(...(fixed ? [ "--job.algo", "pearlhash" ] : []), "--bench_algo_params", "0",
            "--job.dev", `gpu1*[${override}]`, "--new.algo_param.pearlhash", JSON.stringify({ dev: profile })),
          algoParams: { pearlhash: profile },
        });
        const work = live.getSetJob()({
          algo: "pearlhash", blob: "00".repeat(76), job_id: "v3", pearlhash_base_target: "1",
        });
        assert.ok(work.dev.includes(override));
        assert.equal(work.pearlhash_k, 16384);
        live.messageHandler({ type: "hashrate", thread_id: 0, value: { hashrate: "1000" }});
        assert.ok(live.loggedMessages.some((line) => line.includes(":auto) hashrate:")));
      }
    }
  });

  test("PearlHash resolves saved workers and CLI fields together against discovery", async () => {
    const saved = { dev: "gpu1*[k=8192;rank=128],gpu1", tuning: { m: 16384, n: 32768, k: 16384, rank: 1024 }};
    const first = "gpu1*[m=16384;n=32768;k=8192;rank=128]";
    const second = "gpu1*[m=16384;n=32768;k=16384;rank=1024]";
    for (const mode of [ "auto", "fixed", "bench" ]) {
      const profile = "gpu1*[m=16384;n=65536;k=16384;rank=128]";
      const resolve = async (dev, config, discovery = profile) => {
        const options = [ "--job.dev", dev ];
        if (config) { options.push("--new.algo_param.pearlhash", JSON.stringify(config)); }
        const discoveryOptions = {
          platform: "linux", env: { ...nvidiaEnv("8.9"), MOM_SKIP_MSR: "1" }, algoParams: { pearlhash: discovery },
        };
        const fixed = mode === "fixed" ? [ "--job.algo", "pearlhash" ] : [];
        const miner = mode === "bench"
          ? await loadBench("pearlhash", [ "--job.backend", "native", ...options ], discoveryOptions)
          : await loadMine([ ...fixed, "--bench_algo_params", "0", ...options ], discoveryOptions);
        assert.deepEqual(miner.loggedErrors, []);
        if (mode !== "bench") {
          const resolved = miner.global.opt.algo_params.pearlhash;
          if (config?.perf) { assert.equal(resolved.perf, config.perf); }
          return resolved.dev;
        }
        const job = sentJob(miner, "bench");
        const gpu = require("../../gpu-tuning");
        for (const entry of gpu.parseDeviceList(job.dev, "pearlhash")) {
          gpu.applyNativeJobTuning({ ...job }, entry, "pearlhash");
        }
        return job.dev;
      };
      const wider = first.replace("32768", "65536");
      for (const [ dev, expected, config, discovery ] of [
        [ "gpu1*[m=16384;n=32768;rank=1024]", second ],
        [ "gpu1*[m=16384;n=32768]", second, { dev: "gpu1*[rank=1024]" }],
        [ "gpu1", profile, { dev: "gpu1^1", perf: 50 }, profile + "^3" ],
        [ "gpu1", profile, { dev: "gpu1^1" }, profile + "," + profile ],
        [ "gpu1", first + "," + second, saved ],
        [ "gpu1*[n=65536],gpu1", wider + "," + second, saved ],
        [ "gpu1*[rank=1024]", second, { dev: "gpu1", tuning: { n: 32768 }}],
        [ "gpu1", wider, { dev: "gpu1*[k=8192]" }],
      ]) {
        assert.equal(await resolve(dev, config, discovery), expected, mode + ": " + dev);
      }
    }
  });

  testCases([
    [ "GPU tuning precedence is entry, named object, then automatic heuristic",
      "kawpow", "gpu1*[workgroup=128]", "gpu1*[intensity=1000;workgroup=64;dag_workgroup=32]",
      "gpu1*[intensity=2000;workgroup=128;dag_workgroup=64]:auto[sycl-native]",
      { intensity: 2000, workgroup: 256, dag_workgroup: 64 }],
    [ "explicit GPU process counts are not multiplied by duplicate heuristic matches",
      "kawpow", "gpu1^2", "gpu1*8,gpu1*16", "gpu1*[intensity=24]^2:auto[sycl-native]" ],
    [ "Beam layout-only tuning keeps its layout-specific workgroup automatic",
      "beamhash3", "gpu1*[layout=full]", "gpu1*[workgroup=256]", "gpu1*[layout=full]:auto[sycl-native]" ],
  ], async (_t, algo, dev, discovered, expected, tuning = {}) => {
    const miner = await loadMinerWithStubs({ env: nvidiaEnv() });
    miner.global.opt.algo_params = { [algo]: { dev, perf: null, backend: "auto", tuning }};
    const params = miner.publicAlgoParams({ [algo]: discovered });
    assert.deepEqual(JSON.parse(JSON.stringify(params)), { [algo]: expected });
  });

  test("direct GPU benchmark fills omitted primary tuning from device heuristics", async () => {
    const miner = await loadBench("kawpow", [ "--job.dev", "gpu1*[workgroup=128]" ], {
      algoParams: { kawpow: "gpu1*[intensity=4096;workgroup=256]" },
    });
    const job = sentJob(miner, "bench");
    assert.equal(job?.dev, "gpu1*[intensity=4096;workgroup=128]");
    assert.equal(Object.hasOwn(job, "dev_request"), false);
  });

  for (const directive of [ "bench", "test" ]) {
    test(`direct ${directive} consumes automatic GPU backend hints`, async () => {
      const canonicalExpected = require("../vectors/cpu").find(({ name }) => name === "cn/gpu odd batch gpu1*[intensity=1]")?.expected;
      assert.ok(canonicalExpected);
      const automatic = { backend: null, requested: "auto", resolved: "sycl-l0", discovered: "sycl-l0" };
      const explicit = { backend: "sycl-opencl", requested: "sycl-opencl", resolved: "sycl-opencl", discovered: undefined };
      for (const [ name, dev, controlCores, scenario ] of [
        [ "automatic backend with omitted intensity", "gpu1", 1, automatic ],
        [ "automatic backend with explicit intensity", "gpu1*[intensity=1536]", 1, automatic ],
        [ "explicit backend with omitted intensity", "gpu1", 1, explicit ],
        [ "explicit backend with explicit intensity", "gpu1*[intensity=1536]", 0, explicit ],
      ]) {
        const label = `${directive} ${name}`;
        const argv = [ "node", "mom.js", directive, "cn/gpu", ...(directive === "test" ? [ canonicalExpected ] : []),
          "--job.dev", dev, ...(scenario.backend ? [ "--job.backend", scenario.backend ] : []) ];
        const miner = await loadMinerWithStubs({
          argv, env: { MOM_GPU_BACKEND: "intel", MOM_SKIP_MSR: "1" },
          algoParams: { "cn/gpu": "gpu1*[intensity=1536]", "@backend:cn/gpu": "sycl-l0" }, waitForMessageType: directive,
        });
        const job = sentJob(miner, directive, label);
        assert.equal(miner.createdCoreCount(), controlCores, `${label} control discovery count`);
        assertFields(job, {
          dev: "gpu1*[intensity=1536]", backend_request: scenario.requested, backend: scenario.resolved,
        }, label);
        assert.equal(miner.global.opt.algo_params["cn/gpu"]?.backend, scenario.discovered, `${label} discovered backend`);
      }
    });
  }
});

const testArgv = (algo, dev) => [ "node", "mom.js", "test", algo, "expected", "--job.dev", dev ];
const loadTest = (algo, dev, env) => loadMinerWithStubs({ argv: testArgv(algo, dev), waitForMessageType: "test", env });
const testResult = (thread_id, result = "expected") => ({ type: "test", thread_id, value: { result }});

describe("Direct benchmark and native worker commands", () => {
  for (const { name, job, msr, error, defaults } of [
    { name: "rejects a malformed blob before setup", job: { blob_hex: "zz" }, msr: "success", error: "Invalid rx/0 job blob" },
    { name: "rejects a malformed nonce before setup", job: { nonce: "zz" }, msr: "success", error: "Invalid rx/0 nonce" },
    { name: "dispatches once with MSRs skipped", job: {}, msr: "skip", error: null },
    { name: "dispatches its validated snapshot after MSR success", job: {}, msr: "success", error: null },
    { name: "dispatches its validated snapshot after MSR failure", job: {}, msr: "failure", error: null },
    // Configured defaults are only addresses to save: an unreadable MSR set is never written back at exit.
    { name: "writes no configured MSR defaults after MSR failure", job: {}, msr: "failure", error: null, defaults: true },
  ]) {
    test(`direct benchmark ${name}`, () => {
      const blob = "00".repeat(43), savedMsrs = { "msr:0x1a4": "0xf,0xffffffffffffffff" };
      const script = `
        const {EventEmitter} = require("node:events");
        Object.defineProperty(process, "platform", {value: "linux"});
        process.env.MOM_SKIP_MSR = ${JSON.stringify(msr === "skip" ? "1" : "0")};
        delete process.env.MOM_BENCHMARK_CONTROL_STDIN;
        const helper = require("./helper.js");
        const coreEvents = new EventEmitter();
        const observed = {workers: 0, cores: 0, reads: 0, writes: [], jobs: [], error: null};
        helper.cluster_process = () => false; helper.log = () => {};
        helper.recreate_threads = () => { observed.workers++; };
        helper.closeWorkers = () => []; helper.exit_now = () => {};
        helper.create_core = () => {
          observed.cores++;
          return {from: coreEvents, emit_to(name, value) {
            if (name === "write_msr") { observed.writes.push(value); }
            if (name !== "read_msr") { return; }
            observed.reads++;
            if (${JSON.stringify(error === null)}) { global.opt.job.blob_hex = "zz"; global.opt.job.nonce = "zz"; }
            setImmediate(() => coreEvents.emit(
              ${JSON.stringify(msr === "success" ? "read_msr" : "error")},
              ${JSON.stringify(msr === "success" ? savedMsrs : { message: "MSRs unavailable" })}));
          }};
        };
        helper.messageWorkers = ({type, job}) => {
          observed.jobs.push([type, job.blob_hex, job.noncebytes, job.nonceoffset]);
          setImmediate(() => process.emit("SIGTERM"));
          return 1;
        };
        process.once("uncaughtException", (error) => { observed.error = error.message; });
        process.once("beforeExit", () => process.stdout.write(JSON.stringify(observed)));
        process.argv = ["node", "mom.js", "bench", "rx/0", "--job",
          ${JSON.stringify(JSON.stringify({ blob_hex: blob, ...job }))},
          ...${JSON.stringify(defaults ? [ "--new.default_msr.0x1a4", JSON.stringify({ value: "0xf" }) ] : [])}];
        try { require("./mom.js"); } catch (error) { observed.error = error.message; }`;
      const result = runNode([ "-e", script ]);
      assert.equal(result.status, 0, result.stderr);
      assert.deepEqual(JSON.parse(result.stdout), {
        workers: error ? 0 : 1, cores: error || msr === "skip" ? 0 : 1, reads: error || msr === "skip" ? 0 : 1,
        writes: !error && msr === "success" ? [{ ...savedMsrs, algo: "rx/0" }, savedMsrs ] : [],
        jobs: error ? [] : [[ "bench", blob, 4, 39 ]], error,
      });
    });
  }

  test("direct CPU test jobs preserve an optional nonce offset", async () => {
    const miner = await loadTest("rx/0", "cpu");
    const job = sentJob(miner, "test");
    assert.equal(miner.createdCoreCount(), 0);
    assertFields(job, { noncebytes: 4, nonceoffset: undefined });
    assert.equal(Object.hasOwn(job, "dev_request"), false);
  });

  test("native worker commands reject PearlHash certificate versions other than V3", () => {
    const workerScript = `
      process.env["MOM_CLUSTER_WORKER"] = "1"; process.env["thread_id"] = "0";
      const {EventEmitter} = require("node:events");
      const helper = require("./helper.js");
      const from = new EventEmitter();
      helper.create_core = () => ({ from, emit_to(type) { if (type === "close") { setImmediate(() => from.emit("close")); } }});
      helper.exit_now = (code) => process.exit(code);
      if (!helper.cluster_process()) { process.exit(2); }`;
    const baseJob = { algo: "pearlhash", dev: "cpu", blob_hex: "00" };
    for (const version of [ undefined, null, 0, 1, 2, 4, 5 ]) {
      const job = version === undefined ? baseJob : { ...baseJob, pearlhash_cert_version: version };
      const result = runNode([ "-e", workerScript ], {
        input: JSON.stringify({ type: "bench", job }) + "\n" + JSON.stringify({ type: "close" }) + "\n",
      });
      assert.equal(result.status, version === undefined ? 0 : 1, String(version));
    }
  });

  test("a worker command over the worker's line limit fails before it is sent", () => {
    const job = { algo: "cn/gpu", dev: "cpu", blob_hex: "00".repeat(76) };
    const send = (size) => helper.messageWorkers({ type: "bench", job: { ...job, seed_hex: "1".repeat(size) }});
    assert.doesNotThrow(() => send(1024 * 1024 - 256));
    assert.throws(() => send(1024 * 1024), /message line limit/);
  });

  test("a pool job over the worker's line limit leaves the live job and its workers in place", () => {
    const opt = opts.create_default_opts();
    Object.assign(opt, { pools: [ s.mockPoolConfig() ], pool_ids: { active: 0 }, algo_params: { "rx/wow": "cpu", "rx/0": "cpu" }});
    let lastJob = null, recreated = 0;
    const api = require("../../miner/jobs")({
      h: { ...helper, recreate_threads: () => { ++recreated; }, messageWorkers: () => []},
      opt, process, compilerPolicy, gpuTuning: require("../../gpu-tuning"),
      messageHandler: () => undefined, isExiting: () => false, getComputeCore: () => null,
      getLastJob: () => lastJob, setLastJob: (job) => { lastJob = job; },
    });
    const live = api.setJob({ algo: "rx/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "live" });
    assert.throws(() => api.setJob({
      algo: "rx/wow", blob_hex: "11".repeat(43), difficulty: 1, job_id: "huge", seed_hash: "22".repeat(512 * 1024),
    }), /message line limit/);
    assert.equal(lastJob, live);
    assert.equal(recreated, 1);
  });

  test("native worker commands validate complete PearlHash shape and base target", () => {
    const base = { algo: "pearlhash", dev: "cpu", blob_hex: "00", intensity: 128 };
    const shape = { pearlhash_n: 128, pearlhash_k: 2048, pearlhash_rank: 128 };
    const check = (overrides, accepted = false) => assertBenchCommand({ ...base, ...overrides }, accepted);
    for (const field of Object.keys(shape)) {
      const partial = { ...shape };
      delete partial[field];
      check(partial);
    }
    check({ pearlhash_base_target: "a" });
    for (const pearlhash_base_target of [ "", "0x", "g", "0x" + "a".repeat(65) ]) {
      check({ ...shape, pearlhash_base_target });
    }
    // Both worker dimensions must be 32-aligned and keep their indexed ranges within INT32_MAX.
    const limit = 1 << 24;
    for (const [ field, stride ] of [[ "intensity", shape.pearlhash_k ], [ "pearlhash_n", shape.pearlhash_rank ]]) {
      const max = Math.floor(0x7fffffff / stride / 32) * 32;
      for (const value of [ max, 160 ]) { check({ ...shape, [field]: value }, true); }
      for (const value of [ max + 32, limit, limit + 32, 161 ]) { check({ ...shape, [field]: value }); }
    }
    for (const [ overrides, accepted ] of [
      [{}, true ], [{ pearlhash_base_target: "0x" + "a".repeat(64) }, true ],
      [{ pearlhash_k: 960 }, false ], [{ pearlhash_k: 1024 }, false ], [{ pearlhash_k: 1025 }, false ],
      [{ pearlhash_k: shape.pearlhash_rank * 64 }, true ], [{ pearlhash_k: 8320 }, true ],
      [{ pearlhash_k: 65536, pearlhash_rank: 1024 }, true ], [{ pearlhash_k: 65600, pearlhash_rank: 1024 }, false ],
      [{ pearlhash_k: 16384, pearlhash_rank: 1024 }, true ], [{ pearlhash_rank: 64 }, false ],
      [{ pearlhash_k: 32768, pearlhash_rank: 2048 }, false ], [{ pearlhash_k: 3072, pearlhash_rank: 192 }, false ],
      [{ pearlhash_k: 4160, pearlhash_rank: 256 }, true ],
      [{ intensity: 131072, pearlhash_n: 524288, pearlhash_k: 8192, pearlhash_rank: 128 }, true ],
      [{ intensity: 131072, pearlhash_n: 524288, pearlhash_k: 8320, pearlhash_rank: 128 }, true ],
      [{ intensity: 131072, pearlhash_n: 4194304 }, false ],
    ]) { check({ ...shape, ...overrides }, accepted); }
  });

  test("completed direct tests close workers cooperatively on pass and mismatch", async (t) => {
    const passed = await loadTest("rx/0", "cpu");
    passed.messageHandler(testResult(0));
    assertShutdown(passed, 0, [ null ]);

    const failed = await loadTest("rx/0", "cpu");
    let diagnostic = "";
    const write = t.mock.method(fs, "writeSync", (fd, data) => {
      assert.equal(fd, 2); diagnostic += data; return Buffer.byteLength(data);
    });
    try { failed.messageHandler(testResult(0, "mismatch")); } finally { write.mock.restore(); }
    assert.equal(diagnostic, "FAILED: mismatch != expected 1\n");
    assertShutdown(failed, 1, [ null ]);
  });

  test("observed direct test runtime errors preserve status without nested deadlines", async () => {
    for (const [ gracefulOnly, deadlines, exits ] of [[ "1", [ null ], []], [ undefined, [ 3000 ], [ 1 ]]]) {
      const miner = await loadTest("rx/0", "cpu", { MOM_GPU_TEST_GRACEFUL_ONLY: gracefulOnly });
      for (let i = 0; i < 2; ++i) { miner.messageHandler(workerError("runtime error")); }
      await flushImmediate();
      assertShutdown(miner, 1, deadlines, exits);
    }
    const nonTest = await loadMinerWithStubs({ env: { MOM_GPU_TEST_GRACEFUL_ONLY: "1" }});
    nonTest.messageHandler(workerError("runtime error", { fatal: true }));
    assertShutdown(nonTest, 1, [ 3000 ]);
  });
});

describe("Shutdown callbacks and listener cleanup", () => {
  // The permanent error logger remains after a one-shot response and its paired error listener detach.
  function checkListeners({ coreEvents }, pending, count) {
    assert.equal(coreEvents.listenerCount(pending), count, pending);
    assert.equal(coreEvents.listenerCount("error"), count + 1, "error");
  }

  for (const [ name, pending, event, value ] of [
    [ "algorithm-parameter success", "algo_params", "algo_params", { "rx/0": "cpu" }],
    [ "algorithm-parameter error", "algo_params", "error", { message: "late algo params" }],
    [ "MSR success", "read_msr", "read_msr", {}],
    [ "MSR error", "read_msr", "error", { message: "late MSR response" }],
  ]) {
    test(`late ${name} response after shutdown is ignored`, async () => {
      const msr = pending === "read_msr";
      const options = msr ? { platform: "linux", env: { MOM_SKIP_MSR: "0" }} : {};
      const miner = await loadMinerWithStubs({ deferCoreResponses: true, ...options });
      if (msr) {
        miner.coreEvents.emit("algo_params", {});
        checkListeners(miner, "read_msr", 1);
      }
      miner.process.emit("SIGTERM");
      miner.coreEvents.emit(event, value);
      await flushImmediate();
      assert.equal(miner.createdCoreCount(), 1);
      assert.equal(miner.recreatedThreadCount(), 0);
      assertFields(miner, { sentMessages: [], poolConnects: [], loggedErrors: []});
      checkListeners(miner, pending, 0);
    });
  }

  testCases([
    [ "delayed benchmark result after shutdown cannot start the next algorithm", { etchash: "gpu1", kawpow: "gpu1" }],
    [ "delayed last benchmark result after shutdown cannot connect a pool", { etchash: "gpu1" }],
    [ "queued tuning callback after shutdown cannot start another benchmark",
      { etchash: "gpu1*[intensity=4096]" }, true ],
  ], async (_t, algoParams, tune = false) => {
    const options = tune ? { argv: mineArgv("--gpu_tune", "1") } : {};
    const miner = await loadMinerWithStubs({ ...options, algoParams, waitForMessageType: "bench" });
    assert.equal(benchCount(miner), 1);
    if (tune) {
      completeOneBenchmark(miner);
      completeOneBenchmark(miner);
    }
    miner.process.emit("SIGTERM");
    if (!tune) { completeOneBenchmark(miner); }
    await flushImmediate(tune ? 3 : 2);
    assert.equal(benchCount(miner), 1);
    assert.equal(miner.recreatedThreadCount(), 1);
    assert.deepEqual(miner.poolConnects, []);
  });

  test("pool jobs during shutdown do not recreate workers or dispatch", async () => {
    const miner = await loadMine([ "--bench_algo_params", "0" ], { algoParams: { "rx/0": "cpu", "rx/2": "cpu" }});
    const setJob = miner.getSetJob();
    setJob({ algo: "rx/0", blob_hex: "00".repeat(43), difficulty: 1, job_id: "initial" });
    const initialConnects = miner.poolConnects.slice(), initialWorkers = miner.recreatedThreadCount();
    const initialMessages = miner.sentMessages.slice();
    miner.process.emit("SIGTERM");
    const nativeJob = setJob({ algo: "rx/2", blob_hex: "11".repeat(43), difficulty: 1, job_id: "late" });
    assert.equal(nativeJob.algo, "rx/2");
    assert.equal(miner.recreatedThreadCount(), initialWorkers);
    assertFields(miner, { poolConnects: initialConnects, sentMessages: initialMessages });
  });

  test("control-core one-shot responses remove their paired listeners", async () => {
    checkListeners(await loadMinerWithStubs(), "read_msr", 0);
    const failedTuning = await loadMinerWithStubs({ algoParamsError: true, argv: testArgv("kawpow", "gpu1") });
    checkListeners(failedTuning, "algo_params", 0);
  });
});

const loadPearlhashGpu = (env) => loadMinerWithStubs({
  env, algoParams: { pearlhash: "gpu1" }, argv: mineArgv("--job.dev", "gpu1", "--bench_algo_params", "0"),
});

function dispatchPearlhash(miner, fields) {
  miner.getSetJob()({ algo: "pearlhash", blob: "00".repeat(76), ...fields });
  return sentJob(miner, "job");
}

describe("Difficulty and target conversion", () => {
  testRows("diff2target handles numeric zero difficulty", [ 0, 0n, -1 ],
    (value) => assert.equal(helper.diff2target(value), "0000000000000000"));

  testValue("kawpowTarget2diff uses the Eth-style high target word",
    assert.equal, () => helper.kawpowTarget2diff("00000000117edbe19772d0000000000000000000000000000000000000000000"), 62845243145n);

  test("256-bit targets convert to share work", () => {
    assert.equal(helper.target256ToWork("00000000ffff0000000000000000000000000000000000000000000000000000"), 4295032833n);
    for (const [ count, formatted ] of [
      [ 583796823439n, "583.80 GH" ], [ 56546580n, "56.55 MH" ], [ 12004n, "12.00 KH" ], [ "9024999999999999", "9.02 PH" ],
    ]) { assert.equal(helper.formatHashCount(count), formatted); }
    assert.equal(helper.fullDiff2Target(1.5), "aa".repeat(32));
    assert.equal(helper.fullDiff2Target(".5"), "ff".repeat(32));
    assert.equal(helper.fullDiff2Target("1."), "ff".repeat(32));
    assert.equal(helper.fullDiff2Target("1.e1"), (((1n << 256n) - 1n) / 10n).toString(16).padStart(64, "0"));
    assert.throws(() => helper.fullDiff2Target("not-a-number"), /Invalid decimal value/);
  });

  test("scaled target conversions validate positive bigint arguments before difficulty", () => {
    assert.equal(helper.ethDiff2Target(0, 2n), "0".repeat(64));
    assert.equal(helper.fullDiff2Target(0, 2n), "ff".repeat(32));
    for (const value of [ 0n, -1n, 1, "1" ]) {
      for (const fn of [ helper.ethDiff2Target, helper.fullDiff2Target ]) {
        for (const diff of [ 1, 0 ]) { assert.throws(() => Reflect.apply(fn, null, [ diff, value ]), /positive bigint/); }
      }
    }
  });

  testRows("PearlHash V3 targets use the final worker matrix shape", [[ 2048, 128 ], [ 4096, 256 ]], ([ k, rank ]) => {
    const target = helper.pearlhashTarget("1", k, rank);
    assert.equal(target, "0".repeat(59) + "80000");
    assert.equal(helper.pearlhashTargetWork(target, k, rank), (1n << 256n) - 524288n);
  });

  test("PearlHash V3 target overflow saturates at the largest usable target", () => {
    assert.equal(helper.pearlhashTarget("f".repeat(64), 2048, 128), "f".repeat(64));
  });

  test("PearlHash V3 targets apply rank normalization and reject legacy versions", () => {
    const target = helper.pearlhashTarget("1", 4096, 256);
    assert.equal(helper.pearlhashTarget("1", 2048, 128, 3), helper.pearlhashTarget("1", 2048, 128));
    assert.equal(helper.pearlhashTargetWork(target, 4096, 256), helper.target256ToWork(target) * 524288n);
    assertRows([[ 8192, 128 ], [ 4160, 256 ], [ 8320, 128 ]], ([ k, rank ]) =>
      assert.doesNotThrow(() => helper.pearlhashTarget("1", k, rank)));
    assert.doesNotThrow(() => helper.pearlhashTargetWork(target, 8320, 128));
    assert.throws(() => helper.pearlhashTarget("1", 2048, 64, 3), /rank must be a power of two between 128/);
    assert.throws(() => helper.pearlhashTarget("1", 4096, 192), /rank/);
    assert.throws(() => helper.pearlhashTargetWork(target, 2147483648, 256), /PearlHash\.k must/);
    for (const version of [ 0, 1, 2, 5, 2.5, NaN ]) {
      assert.throws(() => helper.pearlhashTarget("1", 4096, 256, version), /certificate version/);
    }
  });

  testRows("target conversion rejects malformed and over-width values", () => [
    [ helper.target2diff, "abc" ], [ helper.target2diff, "00".repeat(9) ],
    [ helper.kawpowTarget2diff, "f".repeat(65) ], [ helper.target256ToWork, "f".repeat(65) ],
    [ helper.target256ToWork, "not-hex" ], [ helper.target256ToWork, [ "ff" ]],
  ], ([ fn, value ]) => assert.throws(() => fn(value), /Invalid target/));

  minerTest("fractional PearlHash difficulty produces a full target", (miner) => {
    const job = dispatchPearlhash(miner, { difficulty: 1.5, job_id: "job" });
    assertFields(job, { target: "aa".repeat(32), noncebytes: 8 });
  });

  test("PearlHash pool targets use the selected GPU profile", async () => {
    const miner = await loadPearlhashGpu({ MOM_GPU_BACKEND: "amd" });
    const job = dispatchPearlhash(miner, { difficulty: 1, job_id: "job", pearlhash_base_target: "1" });
    assert.deepEqual([ job?.pearlhash_k, job?.pearlhash_rank, job?.pearlhash_cert_version, job?.target ],
      [ 2048, 128, 3, "0".repeat(59) + "80000" ]);
  });

  test("PearlHash final pool targets remain unchanged after GPU profile selection", async () => {
    const target = "00000000d1b71758e219652bd3c36113404ea4a8c154c985f06f694467381d7d";
    for (const backend of [ "amd", "nvidia", "intel" ]) {
      const miner = await loadPearlhashGpu({ MOM_GPU_BACKEND: backend, MOM_NVIDIA_COMPUTE_CAPABILITY: "12.0" });
      const job = dispatchPearlhash(miner, { job_id: "final", target });
      assertFields(job, { target, pearlhash_base_target: undefined }, backend);
    }
  });
});

describe("PearlHash job and tuning propagation", () => {
  test("PearlHash V3 jobs reach the worker with the version and final-shape target", async () => {
    const miner = await loadPearlhashGpu(nvidiaEnv());
    const job = dispatchPearlhash(miner, {
      difficulty: 1, job_id: "v3-job", pearlhash_base_target: "1", pearlhash_cert_version: 3,
    });
    assert.ok(job?.pearlhash_k);
    assertFields(job, { pearlhash_cert_version: 3, pearlhash_rank: 128 });
    assert.equal(job.target, helper.pearlhashTarget("1", job.pearlhash_k, job.pearlhash_rank, 3));
    assert.throws(() => miner.getSetJob()({
      algo: "pearlhash", blob: "00".repeat(76), difficulty: 1, job_id: "unsupported", pearlhash_cert_version: 5,
    }), /certificate version/);
  });

  test("PearlHash V3 vector tuning reaches the worker without embedded shape fields", async () => {
    const v3 = require("../vectors/memory-hard").find(({ name }) => name.startsWith("pearlhash v3 "));
    const portable = require("../vectors/equihash").find(({ job }) => job.algo === "pearlhash");
    assert.ok(v3 && portable && typeof v3.expected === "string");
    assert.equal(Object.hasOwn(v3.job, "pearlhash_k"), false);
    assert.equal(Object.hasOwn(v3.job, "pearlhash_rank"), false);
    assertFields(v3.job, { dev: "gpu1*[m=256;k=4096;rank=256]", pearlhash_cert_version: 3 });

    const direct = await loadMinerWithStubs({
      argv: [ "node", "mom.js", "test", "pearlhash", v3.expected, "--job", JSON.stringify(v3.job) ],
      env: nvidiaEnv(), waitForMessageType: "test",
    });
    const shape = { pearlhash_cert_version: 3, pearlhash_k: 4096, pearlhash_rank: 256 };
    assertFields(sentJob(direct, "test"), { dev: v3.job.dev, ...shape });

    const options = { env: nvidiaEnv(), algoParams: { pearlhash: v3.job.dev }};
    const live = await loadMine([ "--bench_algo_params", "0" ], options);
    const submit = (job_id, blob_hex, fields) =>
      live.getSetJob()({ algo: "pearlhash", blob_hex, difficulty: 1, job_id, ...fields });
    const target = { pearlhash_base_target: "1" };
    assertFields(submit("v3-vector", v3.job.blob_hex, { ...target, pearlhash_cert_version: 3 }), shape);
    const invalid = () => submit("invalid-version", v3.job.blob_hex, { pearlhash_cert_version: 5 });
    assert.throws(invalid, /certificate version/);
    assert.equal(submit("v3-default", portable.job.blob_hex, target).pearlhash_cert_version, 3);
  });

  test("PearlHash CLI accepts V3 and V4 and defaults benchmarks to V3", async () => {
    const dev = "gpu1*[m=256;k=4096;rank=256]";
    const bench = (version) => loadMinerWithStubs({
      argv: [ "node", "mom.js", "bench", "pearlhash", "--job.dev", dev,
        ...(version === undefined ? [] : [ "--job.pearlhash_cert_version", String(version) ]) ],
      env: { ...nvidiaEnv(), MOM_SKIP_MSR: "1" },
    });
    for (const version of [ 3, undefined ]) {
      const job = sentJob(await bench(version), "bench");
      assertFields(job, { pearlhash_cert_version: 3, pearlhash_rank: 256 });
      assert.equal(typeof job.pearlhash_cert_version, "number");
    }
    await withOptionErrors(async () => {
      await assert.rejects(() => bench(2.5), /param must be a safe integer/);
      await assert.rejects(() => bench(-1), /param must be non-negative/);
      for (const version of [ 0, 1, 2, 5 ]) {
        await assert.rejects(() => bench(version), /only supports PearlHash certificate version 3 or 4/);
      }
    });
  });
});

describe("Reporting and worker result validation", () => {
  test("perf hashrate formatting uses scaled units", () => {
    for (const [ rate, formatted ] of [
      [ 999.99, "999.99 H/s" ], [ 1000, "1.00 KH/s" ], [ 1000000, "1.00 MH/s" ],
      [ 19891722, "19.89 MH/s" ], [ 1200000000, "1.20 GH/s" ],
    ]) { assert.equal(formatHashrate(rate), formatted); }
    assert.equal(parseFormattedHashrate("19.89", "MH/s"), 19890000);
  });

  test("test report duration formatting uses seconds and minutes", () => {
    assert.equal(specReporter.formatDurationMs(999.9, "999.9"), "999.9ms");
    assert.equal(specReporter.formatDurationMs(1000, "1000"), "1.00 s");
    assert.equal(specReporter.formatDurationMs(198896.794728, "198896.794728"), "3.31 min");
    assert.equal(
      specReporter.rewriteReporterDurations("  ✔ kawpow (198896.794728ms)\nℹ duration_ms 198936.440599\n"),
      "  ✔ kawpow (3.31 min)\nℹ duration 3.32 min\n",
    );
  });

  minerTest("malformed worker messages cannot crash or mutate the master", (miner, opt) => {
    const backgroundJob = { job_id: "background", job_token: "background-token", nonce: "fffffffffffffffe" };
    opt.pools.push(s.mockPoolConfig({ last_job: backgroundJob }));
    opt.pools[1].last_job = backgroundJob;
    opt.pool_ids.active = 0;
    const errorCount = miner.loggedErrors.length;
    const baseResult = { pool_id: "0", job_id: "job", job_token: "token", worker_id: "worker", nonce: "1", hash: "11".repeat(32) };

    for (const message of [
      null, [], { type: "result", value: null }, { type: "result", value: { pool_id: 99 }},
      { type: "last_nonce", value: { pool_id: 99, nonce: "1" }},
      { type: "last_nonce", value: { pool_id: 1, nonce: "not-hex" }},
      { type: "last_nonce", value: { pool_id: 1, nonce: "1".repeat(17) }},
      { type: "last_nonce", value: { pool_id: 1, job_id: "x".repeat(257), job_token: "background-token", nonce: "1" }},
      { type: "last_nonce", value: { pool_id: 1, job_id: "background", job_token: "x".repeat(257), nonce: "1" }},
      { type: "hashrate", thread_id: "__proto__", value: { hashrate: "1" }},
      { type: "hashrate", thread_id: 0, value: { hashrate: "not-a-rate" }},
      testResult(0, 1), { type: "__proto__", value: {}},
      { type: "result", value: { ...baseResult, job_token: "x".repeat(257) }},
      { type: "result", value: { ...baseResult, worker_id: "x".repeat(4097) }},
      { type: "result", value: { ...baseResult, header_hash: "11".repeat(258) }},
      { type: "result", value: { ...baseResult, solution: "11".repeat(404) }},
      { type: "result", value: { ...baseResult, edges: "00000001".repeat(43) }},
    ]) { assert.doesNotThrow(() => miner.messageHandler(message)); }

    assert.equal(miner.poolWrites.length, 0);
    assert.equal(backgroundJob.nonce, "fffffffffffffffe");
    assert.ok(miner.loggedErrors.length > errorCount);
    assertRows(miner.loggedErrors.slice(errorCount), (message) =>
      assert.match(message, /^(Invalid compute core message|Unknown compute core message type)$/));
    for (const [ job_id, nonce, expected ] of [
      [ "background", "1", "fffffffffffffffe" ],
      [ "stale", "ffffffffffffffff", "fffffffffffffffe" ],
      [ "background", "ffffffffffffffff", "ffffffffffffffff" ],
    ]) {
      reportProgress(miner, { pool_id: 1, job_id, job_token: "background-token" }, nonce);
      assert.equal(backgroundJob.nonce, expected);
    }
  });

  minerTest("late worker messages cannot affect a reused pool job ID", (miner, opt) => {
    const currentJob = { job_id: "reused", job_token: "new-token", nonce: "1" };
    opt.pools.push(s.mockPoolConfig({ last_job: currentJob }));
    for (const [ job_token, writes, nonce ] of [[ "old-token", 0, "1" ], [ "new-token", 1, "2" ]]) {
      submitResult(miner, { pool_id: "1", job_id: "reused", job_token, nonce: "2", hash: "11".repeat(32) });
      reportProgress(miner, { pool_id: 1, job_id: "reused", job_token }, "2");
      assert.equal(miner.poolWrites.length, writes);
      assert.equal(currentJob.nonce, nonce);
    }
  });

  minerTest("protocol submit modes reject incomplete worker results", (miner, opt) => {
    const activePool = opt.pools[0];
    const malformed = [
      { mode: "zelhash", value: {}}, { mode: "hoosat", value: {}}, { mode: "conflux", value: {}},
      { mode: "cortex", value: { header_hash: "11".repeat(32) }}, { mode: "beam", value: {}},
      { mode: "raven", value: { header_hash: "22".repeat(32) }}, { mode: "eth", value: { header_hash: "33".repeat(32) }},
    ];
    for (const { mode, value } of malformed) {
      activePool.last_job = { job_id: "job", job_token: "token", submit_mode: mode };
      miner.messageHandler({
        thread_id: 0, type: "result",
        value: { pool_id: "0", job_id: "job", job_token: "token", worker_id: "worker", nonce: "0000000000000001", ...value },
      });
    }
    assert.equal(miner.poolWrites.length, 0);
    assert.equal(miner.loggedErrors.filter((message) => message === "Invalid compute core message").length, malformed.length);
  });

  minerTest("Panthera hash tests wait for every CPU batch result", (miner, opt) => {
    opt.job = { algo: "panthera", dev: "cpu*2" };
    assert.equal(miner.expectedTestThreads({ thread_id: 0 }), 2);
  });

  function checkBatches(miner, order) {
    for (const [ index, thread ] of order.entries()) {
      miner.messageHandler(testResult(thread));
      const expected = index === order.length - 1 ? 0 : null;
      assert.equal(miner.process.exitCode, expected, `result ${index + 1} in order ${order}`);
    }
  }

  for (const algo of [ "rx/0", "panthera" ]) {
    testRows(`${algo} tests count mixed CPU batches independently of result order`, [[ 0, 0, 1 ], [ 0, 1, 0 ], [ 1, 0, 0 ]],
      async (order) => checkBatches(await loadTest(algo, "cpu*2,cpu"), order));

    test(`${algo} tests include repeated processes in mixed CPU batch totals`, async () => {
      const miner = await loadTest(algo, "cpu*2^2,cpu^3");
      for (let thread_id = 0; thread_id < 5; ++thread_id) { assert.equal(miner.expectedTestThreads({ thread_id }), 7); }
      for (const thread_id of [ -1, 5 ]) { assert.equal(miner.expectedTestThreads({ thread_id }), 0); }
      checkBatches(miner, [ 0, 2, 1, 3, 0, 4, 1 ]);
    });
  }

  minerTest("repeated GPU workers may return identical multi-field test results", (miner) => {
    const result = "final_hash mix_hash";
    assert.equal(miner.matchesTestResult("kawpow", `${result} ${result}`, result), true);
    assert.equal(miner.matchesTestResult("kawpow", `${result} wrong_hash`, result), false);
  });
});
