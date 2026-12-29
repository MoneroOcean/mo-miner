"use strict";

const aliases = new Map([
  [ "cuckaroo", "c29" ], [ "cuckaroo29", "c29" ], [ "c29xtm", "c29" ],
  [ "cuckaroo30", "c30" ], [ "c30ctx", "c30" ],
  [ "kawpow1", "kawpow" ], [ "kawpow4", "kawpow" ], [ "progpow_zano", "progpowz" ], [ "progpow_epic", "progpow" ],
  [ "xel/2", "xelishashv3" ], [ "xel/3", "xelishashv3" ], [ "xel/v3", "xelishashv3" ],
]);

/** @param {string | null | undefined} algo */
function normalizeAlgoName(algo) {
  if (algo === null || algo === undefined || algo === "") { return algo; }
  if (typeof algo !== "string") { throw new TypeError("Algorithm name must be a string"); }
  const name = algo.toLowerCase();
  return aliases.get(name) || name;
}

/** @param {string | null} algo */
function isRandomXAlgo(algo) { return Boolean(algo && (algo.startsWith("rx/") || algo === "panthera")); }

/** @param {string} algo */
function usesCryptoNoteHeader(algo) {
  return isRandomXAlgo(algo) || algo === "cn/gpu";
}

/**
 * What the controller knows about one algorithm. An algorithm without a record, or a field left out, takes the
 * default: the `login` dialect, a pool-chosen nonce layout, a compact target and no GPU tuning.
 * @typedef {{
 *   protocol?: string,
 *   header?: "hash32" | "kaspa" | "zcash",
 *   nonce?: {noncebytes: number, nonceoffset: number},
 *   fullTarget?: boolean,
 *   bench?: {blob: string, nonce?: string},
 *   benchHeight?: number,
 *   benchDefault?: "monero-ocean" | "yes",
 *   tuning?: Partial<Record<keyof GpuTuning, string | string[]>>,
 *   main?: keyof GpuTuning,
 *   workgroups?: number[],
 *   fixedIntensity?: boolean,
 *   tuneSearchMode?: boolean,
 *   progpow?: boolean,
 * }} AlgorithmRecord
 * - protocol: the pool dialect; together with "login" its values are the accepted pool `protocol` overrides.
 * - header: a fixed layout with an 8-byte nonce. "hash32": a 32-byte header hash, nonce at 32, Ethash-style targets;
 *   "kaspa": an 80-byte header, little-endian nonce at 72; "zcash": a 140-byte header, 32-byte nonce at 108.
 *   `nonce` gives the other fixed layouts. Benchmark jobs always use it; live jobs follow a pool's own
 *   noncebytes/nonceoffset where one is sent, except for C30, Verthash and BeamHash III, whose searches fix it.
 * - fullTarget: the native search compares a 256-bit target, taken from the pool or its difficulty.
 * - bench: a fixed-size benchmark header; a supplied blob of another length is replaced, `nonce` seeds an unset one.
 * - benchHeight: a mainnet height, so benchmark DAG and table sizes match live jobs (epoch-0 sizes overstate the
 *   rate by about 7-10 %).
 * - benchDefault: benchmarked by default; "monero-ocean" ones are also switched by MoneroOcean profitability.
 * - tuning: the accepted GPU tuning fields, each with the MOM_* variable(s) its kernels read ("" when native takes
 *   it from the job). search_mode, layout and tile set theirs only when not "auto".
 * - main: the primary tuning field (`*N` and summed entries), intensity when absent.
 * - workgroups: the allowed `workgroup` values; fixedIntensity: intensity must be 1.
 * - tuneSearchMode: the first-run tuner also tries both search modes.
 * - progpow: a ProgPoW family member (one kernel with per-coin parameters).
 */

const intensity = { intensity: "" };
/** @type {AlgorithmRecord} */
const progpow = {
  progpow: true, protocol: "raven", header: "hash32", workgroups: [ 64, 128, 256, 512 ],
  tuning: {
    intensity: "", workgroup: "MOM_KAWPOW_WORKGROUP", dag_workgroup: "MOM_KAWPOW_DAG_WORKGROUP",
    dag_chunk: "MOM_KAWPOW_DAG_CHUNK_NODES",
  },
};
/** @type {AlgorithmRecord} */
const fishhashSearch = {
  workgroups: [ 64, 128, 256, 512 ], tuneSearchMode: true,
  tuning: { intensity: "", workgroup: "MOM_FISHHASH_WORKGROUP", search_mode: "MOM_FISHHASH_COOP" },
};
/** @type {AlgorithmRecord} */
const kaspa = {
  protocol: "kaspa", header: "kaspa",
  bench: { blob: "2a".repeat(32) + "52c9f84301000000" + "00".repeat(32) + "0000000000000000" },
};
/** @type {AlgorithmRecord} */
const zcash = { protocol: "zelhash", header: "zcash", benchHeight: 400000, fullTarget: true, tuning: intensity };

/** @type {Record<string, AlgorithmRecord>} */
const ALGORITHMS = {
  "cn/gpu": { benchDefault: "monero-ocean", tuning: intensity },
  "ghostrider": { benchDefault: "monero-ocean" },
  "panthera": { benchDefault: "monero-ocean" },
  "rx/0": { benchDefault: "monero-ocean" },
  // rx/2 remains a useful compatibility benchmark.
  "rx/2": { benchDefault: "yes" },
  "c29": {
    benchDefault: "monero-ocean", main: "seed_workgroup",
    tuning: { seed_workgroup: "MOM_C29_SEED_LOCAL_SIZE", seed_blocks: "MOM_C29_SEED_BLOCKS" },
  },
  "c30": {
    protocol: "cortex", nonce: { noncebytes: 8, nonceoffset: 0 }, fixedIntensity: true, tuning: intensity,
    bench: { blob: "8bbb8897a7967634e15bae662ee23e16e8c85669f3ca0a9e6584f8f4aa41f220", nonce: "1e000000d90820d4" },
  },
  // Heights sampled from coin mainnets (ETC, RVN, EVR, MEWC, CFX) on 2026-12-23.
  "etchash": {
    protocol: "eth", header: "hash32", benchHeight: 25985150, benchDefault: "monero-ocean",
    tuning: { intensity: "", dag_workgroup: "MOM_ETCHASH_DAG_WORKGROUP", dag_chunk: "MOM_ETCHASH_DAG_CHUNK_NODES" },
  },
  "kawpow": { ...progpow, benchHeight: 4681611, benchDefault: "monero-ocean" },
  // Past the terminal epoch, as every live Firo job; a recorded mainnet share.
  "firopow": { ...progpow, benchHeight: 1326124 },
  "evrprogpow": { ...progpow, benchHeight: 2166089 },
  "meowpow": { ...progpow, benchHeight: 2198438 },
  // Zano pools speak ethProxy (eth_submitLogin, eth_getWork, eth_submitWork), Epic pools the Epic node's stratum.
  "progpowz": { ...progpow, protocol: "ethproxy", benchHeight: 3957880 },
  "progpow": { ...progpow, protocol: "epic", benchHeight: 3852820 },
  "octopus": { protocol: "conflux", header: "hash32", benchHeight: 163140572, tuning: intensity },
  // ERG: the first height of the table live jobs use from 2026-12-24, so an 8 GB card benchmarks the table decision
  // its live jobs get.
  "autolykos2": {
    protocol: "erg", header: "hash32", benchHeight: 1945600, benchDefault: "monero-ocean", workgroups: [ 32, 64, 128, 256 ],
    tuning: {
      intensity: "", workgroup: "MOM_AUTOLYKOS2_WORKGROUP", prehash_workgroup: "MOM_AUTOLYKOS2_PREHASH_WORKGROUP",
      table_chunk: "MOM_AUTOLYKOS2_TABLE_CHUNK", search_mode: "MOM_AUTOLYKOS2_SUBGROUP_COOP",
    },
  },
  "fishhash": { ...fishhashSearch, protocol: "ironfish", header: "hash32" },
  "karlsenhashv2": { ...kaspa, ...fishhashSearch },
  "walahash": { ...kaspa, tuning: { intensity: "MOM_WALAHASH_INTENSITY" }},
  "hoohash": {
    ...kaspa, protocol: "hoosat", workgroups: [ 64, 128, 256 ],
    tuning: { intensity: "MOM_HOOHASH_INTENSITY", workgroup: "MOM_HOOHASH_WORKGROUP" },
  },
  "xelishashv3": {
    protocol: "xelis", nonce: { noncebytes: 8, nonceoffset: 40 }, bench: { blob: "00".repeat(112) },
    tuning: { intensity: "MOM_XELISHASHV3_INTENSITY" },
  },
  "nexapow": {
    protocol: "echelon", nonce: { noncebytes: 8, nonceoffset: 40 }, fullTarget: true,
    bench: {
      blob: "0a4ac49b2d02e3c8d12c7093255ba7c49624f9c374d9f1c2f8e37c58705e74b010000000000000001182dc5800000000",
      nonce: "1182dc5800000000",
    },
    tuning: { intensity: "MOM_NEXAPOW_INTENSITY" },
  },
  // QPoW: mining hash, nonce high half, search counter (sycl/qpow/qpow.cpp).
  "qpow": {
    nonce: { noncebytes: 8, nonceoffset: 64 }, fullTarget: true, bench: { blob: "00".repeat(72) },
    tuning: { intensity: "MOM_QPOW_INTENSITY" },
  },
  "verthash": {
    protocol: "verthash", nonce: { noncebytes: 4, nonceoffset: 76 }, fullTarget: true, bench: { blob: "00".repeat(80) },
    tuning: intensity,
  },
  // PearlHash is a headline GPU PoUW number, though MoneroOcean does not switch to it.
  "pearlhash": {
    protocol: "pearlhash", fullTarget: true, benchDefault: "yes", main: "m",
    tuning: {
      m: "", n: "", k: "", rank: "", cache_block: [ "MOM_PEARLHASH_AMD_DP4A_CACHE_BLOCK", "MOM_PEARLHASH_CU_BLK" ],
      tile: "MOM_PEARLHASH_AMD_DP4A_TILE",
    },
  },
  // Equihash benchmark headers (140 bytes). 192,7 counts input solves; ZHash and ZelHash count proofs.
  "equihash192_7": {
    ...zcash, fixedIntensity: true,
    bench: {
      blob:
        "04000000ecf888bb9e8440dff1eca5ff69c277e85462f306ec785719a76e4dd20f0b0000" +
        "c450f3fd2a66b462f4133c48cc636655ac055de95072bd693514c9c7156dfa8de" +
        "2004d086a6929b60cb4e4efbbfcf41d3fda50ad985fc421c990217a1daef400c5" +
        "8d776ad03c141e8001fde00f6dcbadb169c9131b3a07c44e9b11ca00000000000000005b15db75",
    },
  },
  "zhash": {
    ...zcash, fixedIntensity: true,
    bench: {
      blob:
        "0400000008e9694cc2120ec1b5733cc12687b609058eec4f7046a521ad1d1e3049b40000" +
        "3e7420ed6f40659de0305ef9b7ec037f4380ed9848bc1c015691c90aa16ff393" +
        "0000000000000000000000000000000000000000000000000000000000000000" +
        "c9310d5874e0001f" +
        "000000000000000000000000000000010b000000000000000000000000666666",
    },
  },
  // Flux mainnet block 400000: each Wagner solve finds 2 distinct proofs in about 2.2 s on a B580, so the reported
  // Sol/s is the solver's true throughput.
  "zelhash": {
    ...zcash, main: "slots", tuning: { slots: "MOM_ZELHASH_SLOTS" },
    bench: {
      blob:
        "04000000a8675c842f7a1342fadd00cd9b4e4909526b1c0ab5a747c5529b4deb13000000" +
        "ce7d6ea2452245925fc70c3a08a3c3dd2ca4beab7481f237a19751666bfd25c3" +
        "0fd282d94b1e1a7f2c57eb3fb9e2853d990753fa137e13c99bd43f220d4fce69" +
        "90e44f5dce28421d" +
        "600000160000000000000000000000000000000000000000000000009cfd1100",
    },
  },
  // BeamHash III: one Wagner solve per dispatch over a deterministic M4-shaped prework(32) || nonce(8) ||
  // extranonce(4). A nonzero nonce keeps the native path from classifying the dispatch as an is_test gen run.
  // workgroup also sizes the compact layout (native clamps that to 512); an explicit compact_workgroup is written
  // after it and therefore wins.
  "beamhash3": {
    protocol: "beam", nonce: { noncebytes: 8, nonceoffset: 32 }, main: "workgroup",
    bench: {
      blob: "fc40996a518c221384c9f2542ca811cd66c4ccddb001ef40b9f9ba059c20352e010000000000000000000000",
      nonce: "0100000000000000",
    },
    tuning: {
      workgroup: [ "MOM_BEAMHASH3_WORKGROUP", "MOM_BEAMHASH3_COMPACT_WG" ], compact_workgroup: "MOM_BEAMHASH3_COMPACT_WG",
      scatter_workgroup: "MOM_BEAMHASH3_SCATTER_WG", layout: "MOM_BEAMHASH3_COMPACT",
    },
  },
};

/** @param {string} algo @returns {AlgorithmRecord} */
function algorithmRecord(algo) { return Object.hasOwn(ALGORITHMS, algo) ? ALGORITHMS[algo] ?? {} : {}; }

/** @param {(record: AlgorithmRecord) => boolean} test */
const algosWhere = (test) => new Set(Object.keys(ALGORITHMS).filter((algo) => test(algorithmRecord(algo))));
const PROGPOW_ALGOS = algosWhere((record) => record.progpow === true);
const ZCASH_HEADER_ALGOS = algosWhere((record) => record.header === "zcash");
const MONERO_OCEAN_ALGOS = algosWhere((record) => record.benchDefault === "monero-ocean");
const DEFAULT_BENCH_ALGOS = algosWhere((record) => record.benchDefault !== undefined);
const POOL_PROTOCOL_BY_ALGO = new Map(Object.entries(ALGORITHMS).flatMap(
  ([ algo, record ]) => record.protocol ? [[ algo, record.protocol ]] : []));

module.exports = {
  normalizeAlgoName, isRandomXAlgo, usesCryptoNoteHeader, algorithmRecord,
  PROGPOW_ALGOS, ZCASH_HEADER_ALGOS, MONERO_OCEAN_ALGOS, DEFAULT_BENCH_ALGOS, POOL_PROTOCOL_BY_ALGO,
};
