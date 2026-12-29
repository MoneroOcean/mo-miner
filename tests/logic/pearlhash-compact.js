"use strict";

const { runInNewContext } = require("node:vm");
const {
  test, assert, path, repo, buildCpp, expectRun, extractCppBlock, plainTempDir, read, writeFiles,
} = require("../common/host-test");

const compactSource = read("sycl/pearlhash/cuda-compact-kernel.inc");
const normalize = (code) => code.replace(/\/\/[^\n]*/gu, "").replace(/\s+/gu, " ").replace(/ ?([^\w\s]) ?/gu, "$1");
const jsScalar = (expr) => expr.replace(/selector_byte<(\d)>\(following\)/gu, "((following >>> (8*$1)) & 255)")
  .replace(/\b(?:uint64_t|uint32_t|int)\(/gu, "Number(").replace(/\b(0x[0-9a-f]+|\d+)u\b/giu, "$1");

/** Execute scalar expressions only; collective instructions are independently GPU-qualified. */
function scalarBody(code, declaration) {
  const block = normalize(extractCppBlock(code, declaration));
  return jsScalar(block.slice(block.indexOf("{") + 1, block.lastIndexOf("}"))
    .replace(/static_assert\([^;]+;/gu, "").replace(/#pragma unroll/gu, "")
    .replace(/\b(?:constexpr|const) (?:uint32_t|uint64_t|int|uint4) /gu, "const ")
    .replace(/\b(?:uint4|uint32_t) (?=[a-z])/gu, "let ")
    .replace(/for\(int /gu, "for(let ").replace(/if constexpr\(/gu, "if("));
}

test("PearlHash compact transposed MMA and last-use refill preserve every cell", () => {
  let calls = 0;
  const ref = (words, i) => {
    assert.ok(Number.isInteger(i) && i >= 0 && i < words.length);
    return { words, i, valueOf: () => words[i] };
  };
  const deltas = ([ a0, a1, a2, a3, b0, b1 ]) => [
    Math.imul(a0, b0) + Math.imul(a1, b1), Math.imul(a2, b0) + Math.imul(a3, b1),
    Math.imul(a0 ^ a3, b0) + Math.imul(a1 ^ a2, b1), Math.imul(a0, b1) + Math.imul(a3, b0),
  ];
  const fma = (...args) => {
    assert.equal(args.length, 14);
    ++calls;
    const values = deltas(args.slice(4, 10).map(Number)), before = args.slice(10, 14).map(Number);
    for (let i = 0; i < 4; ++i) {
      assert.equal(args[i].i, args[10 + i].i);
      args[i].words[args[i].i] = before[i] + values[i];
    }
  };
  const bind = (body) => body.replace(
    "auto a=recast<uint32_t>(fragment_a);auto c=recast<uint32_t>(accumulator);",
    "const a=(i)=>ref(fragment_a,i);const c=(v,m,n)=>ref(accumulator,v+4*(m+4*n));")
    .replaceAll("SM80_16x8x32_S32U8U8S32_TN::fma", "fma");
  const pair = runInNewContext(`((Pair,bv,fragment_a,accumulator)=>{${bind(scalarBody(compactSource, "__device__ __forceinline__ void mma_column_pair("))}})`, { ref, fma });
  const finishText = bind(scalarBody(compactSource, "__device__ __forceinline__ void finish_pair_and_load_next_a("))
    .replace("cute::cast_smem_ptr_to_uint(&storage.ebr_rank[owner*8192])", "owner*8192")
    .replace("RawBPair pending{};", "let pending={};")
    .replace(/a\((group\*4(?:\+\d+)?)\)=p\.([xyzw]);/gu, "fragment_a[$1]=p.$2;");
  const finish = runInNewContext(`((bv,fragment_a,accumulator,owner,following,future)=>{const storage={};${finishText}})`, {
    ref, fma, kPitchB: 256,
    load_private_b_rows: (first, second) => {
      const group = second / 2048;
      assert.ok(Number.isInteger(group) && group >= 0 && group < 4);
      assert.equal(first, 16 + 2048 * group);
      return { group, following: 123456 };
    },
    finish_private_b: (p) => Object.fromEntries([ "x", "y", "z", "w" ].map((s, i) => [ s, (p.following + 19 * (4 * p.group + i)) >>> 0 ])),
  });
  for (const seed of [ 0, 1, 0x5a17c0de, 0xffffffff ]) {
    for (const future of [ false, true ]) {
      const expected = Uint32Array.from({ length: 192 }, (_, i) => (seed + 97 * i) >>> 0), actual = expected.slice();
      const old = Uint32Array.from({ length: 16 }, (_, i) => (seed ^ (197 * i + 53)) >>> 0), input = old.slice();
      calls = 0;
      for (let p = 0; p < 6; ++p) {
        const v = (seed + Math.imul(0x9e3779b9, p + 1)) >>> 0;
        const bv = { x: v, y: (v ^ 0x7feb352d) >>> 0, z: (v + 0x846ca68b) >>> 0, w: Math.imul(v, 17) >>> 0 };
        if (p < 5) { pair(p, bv, input, actual); } else { finish(bv, input, actual, 0, 123456, future); }
        for (let m = 0; m < 4; ++m) {
          for (let half = 0; half < 2; ++half) {
            const d = deltas([ ...old.subarray(4 * m, 4 * m + 4), half ? bv.z : bv.x, half ? bv.w : bv.y ]);
            for (let k = 0; k < 4; ++k) { expected[k + 4 * (m + 4 * (2 * p + half))] += d[k]; }
          }
        }
      }
      assert.equal(calls, 48);
      assert.deepEqual(actual, expected);
      assert.deepEqual(input, future ? Uint32Array.from({ length: 16 }, (_, i) => 123456 + 19 * i) : old);
    }
  }
});

test("PearlHash compact private-B row bases preserve every rank and refill address", () => {
  const helper = normalize(extractCppBlock(compactSource, "__device__ __forceinline__ void finish_pair_and_load_next_a("));
  const owner = helper.match(/&storage\.ebr_rank\[([^\]]+)\]/u)?.[1];
  const first = helper.match(/first_row=(base[^;]+);/u)?.[1];
  const second = helper.match(/second_row=(base[^;]+);/u)?.[1];
  const refill = helper.match(/if\(group<3\)pending=load_private_b_rows\(([^;]+)\);/u)?.[1];
  assert.ok(owner && first && second && refill);
  const bases = runInNewContext(`((storageBase,owner,following)=>{const kPitchB=256,base=storageBase+(${owner});return [${jsScalar(first)},${jsScalar(second)}];})`);
  const next = runInNewContext(`((first_row,second_row,group)=>[${jsScalar(refill)}])`);
  let cases = 0;
  for (const storageBase of [ 0, 1024, 4096 ]) {
    for (let own = 0; own < 4; ++own) {
      for (let a = 0; a < 128; ++a) {
        for (let b = 0; b < 128; ++b) {
          const [ x, y ] = bases(storageBase, own, ((b << 24) | (a << 16) | (23 << 8) | 19) >>> 0);
          for (let group = 0; group < 4; ++group) {
            const actual = group ? next(x, y, group - 1) : [ x, y ], row = own * 64 + group * 16;
            const slab = (rank) => (Math.floor(row / 16) * 128 + rank) * 16 + row % 16;
            assert.deepEqual(Array.from(actual), [ storageBase + slab(a), storageBase + slab(b) ]);
            ++cases;
          }
        }
      }
    }
  }
  assert.equal(cases, 786432);
});

test("PearlHash compact B upload is a bijective aligned slab layout", () => {
  const upload = normalize(extractCppBlock(compactSource, "__device__ __forceinline__ void upload_noise_words("));
  const expression = upload.match(/if constexpr\(Rows==256\)output\[([^\]]+)\]/u)?.[1];
  assert.ok(expression);
  const offset = runInNewContext(`(row,rank,byte)=>${expression.replace("row/16", "Math.floor(row/16)")}`);
  const seen = new Set();
  for (let row = 0; row < 256; row++) {
    for (let rank = 0; rank < 128; rank++) {
      const actual = offset(row, rank, 0);
      assert.equal(actual, (Math.floor(row / 16) * 128 + rank) * 16 + row % 16);
      assert.ok(actual >= 0 && actual < 32768 && !seen.has(actual));
      seen.add(actual);
      if (row % 16 === 0) { assert.equal(actual % 16, 0); }
    }
  }
  assert.equal(seen.size, 32768);
});

test("PearlHash compact initial and rolling producers retain all transposed A packets", () => {
  const make = (x, y, z, w) => ({ x: x >>> 0, y: y >>> 0, z: z >>> 0, w: w >>> 0 });
  const raw = (first, second) => make(first + 1, first + 3, second + 5, second + 7);
  const fill = runInNewContext(
    `((Initial,storage,slot,warp,lane,packed,global_row_base,seed)=>{${scalarBody(compactSource, "__device__ __forceinline__ void produce_fragment_stage(")}})`,
    { kPitchA: 208, make_uint4: make, rank_pair_packet: raw, apply_a_prefix: (p) => { p.x ^= 0x12345; } });
  const next = runInNewContext(
    `((Extra,storage,slot,owner,group,lane,p)=>{${scalarBody(compactSource, "__device__ __forceinline__ void publish_pending_a(")}})`,
    { make_uint4: make, kByteBias: 0x40404040 });
  const empty = () => ({ eal_rank: 0, a_stage: Array.from({ length: 2 }, () =>
    Array.from({ length: 2 }, () => Array.from({ length: 6 }, () => Array(32).fill(null)))) });
  for (const prefix of [ false, true ]) {
    for (const first of [ 0, 7, 31, 63, 127 ]) {
      const second = 127 - first, storage = empty(), published = empty(), packed = first | (second << 8);
      for (let slot = 0; slot < 2; ++slot) {
        for (let warp = 0; warp < 8; ++warp) {
          for (let lane = 0; lane < 32; ++lane) {
            fill(prefix, storage, slot, warp, lane, packed, 0, 0);
            const owner = warp >> 2, group = warp & 3;
            for (const extra of group < 2 ? [ false, true ] : [ false ]) {
              const p = group + (extra ? 4 : 0), row = owner * 96 + p * 16, v = raw(first * 208 + row, second * 208 + row);
              next(extra, published, slot, owner, group, lane, { first: make(v.x, v.y, v.z, v.w), second: make(0, 0, 0, 0) });
              assert.deepEqual(published.a_stage[slot][owner][p][lane],
                make(v.x + 0x40404040, v.z + 0x40404040, v.y + 0x40404040, v.w + 0x40404040));
            }
          }
        }
      }
      for (let slot = 0; slot < 2; ++slot) {
        for (let owner = 0; owner < 2; ++owner) {
          for (let p = 0; p < 6; ++p) {
            const row = 96 * owner + 16 * p, v = raw(first * 208 + row, second * 208 + row);
            if (prefix && owner === 0 && p === 0) { v.x ^= 0x12345; }
            for (let lane = 0; lane < 32; ++lane) {
              assert.deepEqual(storage.a_stage[slot][owner][p][lane], make(v.x, v.z, v.y, v.w));
            }
          }
        }
      }
    }
  }
});

test("PearlHash compact cold permutations and result origins open the same public cells", () => {
  const upload = normalize(extractCppBlock(compactSource, "__device__ __forceinline__ void upload_noise_words("));
  const physical = upload.match(/const int physical_row=([^;]+);/u)?.[1];
  assert.ok(physical);
  const integerPhysical = physical.replace("(row%96)/8", "Math.floor((row%96)/8)")
    .replace("row/96", "Math.floor(row/96)").replace("(row%64)/16", "Math.floor((row%64)/16)")
    .replace("row/64", "Math.floor(row/64)");
  const map = runInNewContext(`((Rows,row)=>(${integerPhysical}))`);
  for (const rows of [ 192, 256 ]) {
    const seen = new Set();
    for (let row = 0; row < rows; ++row) {
      const p = Number(map(rows, row));
      assert.ok(Number.isInteger(p) && p >= 0 && p < rows);
      seen.add(p);
    }
    assert.equal(seen.size, rows);
  }
  const flat = normalize(compactSource);
  const rowText = flat.match(/const uint32_t row=([^;]+);/u)?.[1], colText = flat.match(/const uint32_t col=([^;]+);/u)?.[1];
  assert.ok(rowText && colText);
  const origin = runInNewContext(`((block_m,block_n,warp_m,warp_n,lane)=>{const row_offset=0;return [${jsScalar(rowText)},${jsScalar(colText)}];})`);
  for (const [ blockM, blockN ] of [[ 0, 0 ], [ 1, 1 ], [ 169, 59 ]]) {
    const cells = new Set();
    for (let wa = 0; wa < 2; ++wa) {
      for (let wb = 0; wb < 4; ++wb) {
        for (let lane = 0; lane < 32;++lane) {
          const [ row, col ] = origin(blockM, blockN, wa, wb, lane), actual = new Set(), expected = new Set();
          for (let r = 0; r < 24; ++r) {
            for (let c = 0; c < 8; ++c) { expected.add(`${row + 16 * Math.floor(r / 2) + r % 2}:${col + 64 * Math.floor(c / 2) + 8 * (c % 2)}`); }
          }
          for (let m = 0; m < 4; ++m) {
            for (let n = 0; n < 12; ++n) {
              for (let v = 0; v < 4; ++v) {
                const nativeRow = 16 * m + (lane >> 2) + 8 * (v >> 1), nativeCol = 8 * n + 2 * (lane & 3) + (v & 1);
                const a = blockM * 192 + map(192, wa * 96 + nativeCol), b = blockN * 256 + map(256, wb * 64 + nativeRow);
                assert.ok(a >= 0 && a < 32640 && b >= 0 && b < 15360);
                const key = `${a}:${b}`;
                assert.ok(!cells.has(key));
                cells.add(key);
                actual.add(key);
              }
            }
          }
          assert.deepEqual(actual, expected);
        }
      }
    }
    assert.equal(cells.size, 49152);
  }
});

test("PearlHash selector emits descending bank pressure with deterministic ties", () => {
  const selector = extractCppBlock(compactSource, "void selector_prepare(");
  const flat = normalize(extractCppBlock(selector, "  if(warp==0){\n    const auto* g=groups[lane&15];"));
  const body = jsScalar(flat.slice(flat.indexOf("{") + 1, flat.lastIndexOf("}")).replace(/#pragma unroll/gu, "")
    .replace(/\bconst auto\*/gu, "const ").replace(/\bconst (?:uint32_t|unsigned|int) /gu, "const ")
    .replace(/\bunsigned index=/gu, "let index=").replace(/for\(int /gu, "for(let ").replace(/__shfl_sync/gu, "shuffle"));
  const rankStart = body.indexOf("let index=0;");
  assert.ok(rankStart > 0, "descending group key and tie-break");
  const keyFor = runInNewContext(`((groups,lane)=>{${body.slice(0, rankStart)}return key;})`);
  const orderFor = runInNewContext(`((groups,keyFor)=>{const canonical=new Array(16),warp=0,shuffle=(_m,_k,peer)=>keyFor(groups,peer);for(let lane=0;lane<16;++lane){${body}}return canonical;})`);
  const profiles = [
    [ 0, 0, 0, 0 ], [ 1, 1, 0, 0 ], [ 0, 0, 1, 0 ], [ 1, 1, 0, 1 ],
    [ 3, 1, 2, 1 ], [ 1, 3, 2, 1 ], [ 4, 2, 3, 0 ], [ 1, 1, 1, 1 ],
    [ 2, 2, 2, 2 ], [ 0, 0, 3, 1 ], [ 2, 2, 2, 1 ], [ 4, 4, 4, 4 ],
    [ 0, 0, 0, 2 ], [ 7, 0, 5, 1 ], [ 1, 0, 0, 0 ], [ 0, 1, 0, 0 ],
  ];
  const actual = orderFor(profiles.map((p) => p.map((maximum) => ({ maximum }))), keyFor);
  const expected = profiles.map(([ a0, a1, b0, b1 ], group) => ({ group, score: (b0 + b1) * 128 + 16 * b0 + 2 * (a0 + a1) }))
    .sort((a, b) => b.score - a.score || b.group - a.group);
  assert.equal(new Set(actual).size, 16, "group destinations form a permutation");
  for (let slot = 0; slot < expected.length; ++slot) {
    assert.equal(actual[expected[slot].group], slot, `group ${expected[slot].group} destination`);
  }
  assert.ok(actual[10] < actual[5] && actual[5] < actual[4], "equal pressure uses descending group id");
  assert.ok(actual[15] < actual[14], "two-way pressure tie is deterministic");
});

const skipHostCpp = { skip: process.platform === "win32" ? "requires a host C++ compiler" : false };
function runHostCpp(t, prefix, nativeFile, extraFlags, files) {
  const fixture = plainTempDir(t, prefix);
  if (files) { writeFiles(fixture, files); }
  const exe = buildCpp(path.join(fixture, "runner"), [ ...extraFlags(fixture), path.join(__dirname, "../native", nativeFile) ]);
  return expectRun(exe, [], { timeout: 5000 }).stdout;
}

test("PearlHash compact policy binds canonical key, openings and target geometry", skipHostCpp, (t) => {
  const stdout = runHostCpp(t, "mom-pearl-compact-policy-", "pearlhash-compact-policy.cpp",
    (fixture) => [ "-I" + fixture, "-I" + repo ], {
      "compact_profile.inc": extractCppBlock(read("sycl/pearlhash/compact-policy.inc"), "struct CompactProfile {") + ";\n",
      "config_pattern.inc": extractCppBlock(read("sycl/pearlhash/host.inc"), "static void config_bytes_pattern("),
    });
  assert.match(stdout, /P24_SOURCE_POLICY_PASS/u);
});

test("compact NVIDIA profiles launch whole waves of the executed kernel CTA", skipHostCpp, (t) => {
  const kernel = normalize(compactSource);
  const constant = (name) => {
    const values = new Set([ ...kernel.matchAll(new RegExp(`(?<!\\w)${name}=(\\d+)(?=[,;])`, "gu")) ].map((m) => m[1]));
    assert.equal(values.size, 1, name);
    return [ ...values ][0];
  };
  const stdout = runHostCpp(t, "mom-pearl-compact-cta-", "pearlhash-compact-cta.cpp",
    () => [ `-DCOMPACT_CTA_M=${constant("kCtaM")}`, `-DCOMPACT_CTA_N=${constant("kCtaN")}` ]);
  assert.ok(Number(/checked=(\d+)/u.exec(stdout)?.[1]) >= 200, stdout);
});
