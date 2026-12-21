"use strict";

const net = require("node:net");
const { normalizeFingerprint } = require("../pool/tls");
const { errorMessage } = require("../helper/validate");

/**
 * @param {{
 *   o: {
 *     is_config_file(file: string): boolean,
 *     load_config(opt: MinerOptions, file: string): unknown,
 *     opt_help: UnknownRecord,
 *     parse_opt(opt: object, help: UnknownRecord, arg: string, value: string, base: string): boolean,
 *     pool_create(url: string, port: number, tls: boolean, login: string, pass: string): PoolConfig,
 *     print_help(message?: string): never,
 *   },
 *   opt: MinerOptions,
 *   normalizeAlgoName(algo: string | null | undefined): string | null | undefined,
 * }} dependencies
 */
module.exports = ({ o, opt, normalizeAlgoName }) => {
  /** @param {string} value */
  function parsePoolPort(value) {
    const match = value.match(/^(\d+)((?:tls)?)$/);
    if (!match) { return o.print_help("Wrong pool port: " + value); }
    const port = Number(match[1]);
    if (port < 1 || port > 65535) { return o.print_help("Wrong pool port: " + value); }
    return { port, is_tls: match[2] === "tls" };
  }

  // Parse `host:port[tls]` or `[ipv6]:port[tls]`.
  /** @param {string} uri */
  function parsePoolUri(uri) {
    let url, portText;
    if (uri.startsWith("[")) {
      const match = uri.match(/^\[([^[]+)\]:(\d+(?:tls)?)$/);
      url = match?.[1];
      portText = match?.[2];
      if (!url || !portText || net.isIP(url) !== 6) { return o.print_help("Wrong pool URI: " + uri); }
    } else {
      const parts = uri.split(":");
      [ url, portText ] = parts;
      if (!url || portText === undefined || parts.length > 2) { return o.print_help("Wrong pool URI: " + uri); }
    }
    return { url, ...parsePoolPort(portText) };
  }

  /** @param {string[]} args */
  function parseMineArgs(args) {
    const first = args.shift();
    if (first === undefined) { return o.print_help("Directive \"mine\" needs 1+ parameters"); }
    if (o.is_config_file(first)) {
      o.load_config(opt, first);
      return null;
    }
    const login = args.shift();
    if (login === undefined) { return o.print_help("Directive \"mine\" needs 2+ parameters"); }
    const pass = args[0] !== undefined && !args[0].startsWith("--") ? args.shift() || "" : "";
    const { url, port, is_tls } = parsePoolUri(first);
    opt.pool_ids.primary = opt.pools.length;
    opt.pools.push(o.pool_create(url, port, is_tls, login, pass));
    return opt.pool_ids.primary;
  }

  // Apply the remaining `--option value` pairs; --tls-fingerprint pins the positional primary pool.
  /** @param {string[]} args */
  function parseRemainingOptions(args) {
    while (args.length) {
      const arg = args.shift();
      const value = args.shift();
      if (arg === undefined || value === undefined) { return o.print_help("Unparsed option: " + arg); }
      if (arg === "--tls-fingerprint") {
        const primary = opt.pool_ids.primary === null ? undefined : opt.pools[opt.pool_ids.primary];
        if (!primary?.is_tls) { return o.print_help("--tls-fingerprint requires a TLS primary pool"); }
        try { primary.tls_fingerprint = normalizeFingerprint(value); } catch (error) {
          return o.print_help(errorMessage(error));
        }
      } else if (!o.parse_opt(opt, o.opt_help, arg, value, "")) {
        return o.print_help("Unparsed option: " + arg);
      }
    }
  }

  /** @param {string[]} argv @param {MinerTestState} test */
  return function parseArgs(argv, test) {
    const args = argv.slice(2);
    const directive = args.shift();
    if (directive === "--help") { return o.print_help(); }
    if (directive === undefined) { return o.print_help("No directive specified"); }
    let positionalPrimary = null;
    if (directive === "mine") {
      positionalPrimary = parseMineArgs(args);
    } else if (directive === "test" || directive === "bench") {
      const algo = args.shift();
      if (directive === "test") {
        const expected = args.shift();
        if (algo === undefined || expected === undefined) {
          return o.print_help('Directive "test" needs two parameters');
        }
        test.result_hash_hex = expected;
      } else if (algo === undefined) { return o.print_help('Directive "bench" needs one parameter'); }
      opt.job.algo = algo || null;
    } else if (directive !== "algos") {
      return o.print_help("Unknown directive " + directive);
    }
    parseRemainingOptions(args);
    opt.job.algo = normalizeAlgoName(opt.job.algo) || null;
    if (positionalPrimary !== null && positionalPrimary === opt.pool_ids.primary && !opt.job.algo) {
      const pool = opt.pools[positionalPrimary];
      if (!pool) { return o.print_help("Positional primary pool is missing"); }
      // Subscribe requires a preset algorithm; automatic switching consumes pushed login jobs.
      // Config-file pools retain their explicit handshake, and backup/donation pools are untouched.
      pool.use_subscribe = false;
    }
    return directive;
  };
};
