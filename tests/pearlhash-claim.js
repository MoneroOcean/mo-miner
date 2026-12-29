"use strict";

const { test, assert, fs, path, assertMatches, assertRows } = require("./common/host-test");
const { runWorker } = require("./common/rest-worker");
const vm = require("node:vm");

const readPearl = (file) => fs.readFileSync(path.join(__dirname, "../sycl/pearlhash", file), "utf8");
const evalVm = (code, context = {}) => vm.runInNewContext(code, context, {
  timeout: 1000, contextCodeGeneration: { strings: false, wasm: false },
});

test.describe("PearlHash claim verification", { concurrency: false }, () => {
  test("PearlHash DG2 paired packing preserves operands and transcripts", () => {
    const matrix = readPearl("matrix.inc"), kernel = readPearl("dpasw-search.inc");
    const extract = (source, pattern) => {
      const value = source.match(pattern)?.[1];
      assert.equal(typeof value, "string", `Missing production layout operation: ${pattern}`);
      return value;
    };
    const offset = (names, body) => evalVm(`(${names.join(",")}) => ${body}`, { Math });
    const scalar = (body) => body.replaceAll("static_cast<size_t>(k)", "k").replaceAll("static_cast<size_t>(k / 32)", "(k / 32)")
      .replaceAll("(j / 8)", "Math.floor(j / 8)").replaceAll("(r / 4)", "Math.floor(r / 4)")
      .replace(/(?:static_cast<(?:int|size_t|unsigned)>|size_t|int)\(/g, "(");
    const packA = offset([ "i", "c", "k" ], scalar(extract(matrix, /ap\[([^\]]*\(c & 31\))\] = v;/u)));
    const packB = offset([ "r", "j", "k" ], "Math.floor(j / 8) * k * 8 + Math.floor(r / 4) * 32 + (j % 8) * 4 + r % 4");
    const wordColumn = offset([ "word", "k" ], scalar(extract(matrix, /const size_t j = (\(word \/[^;]+);/u)).replace("word / (k * 2)", "Math.floor(word / (k * 2))"));
    const wordRow = offset([ "word", "k" ], scalar(extract(matrix, /const size_t r0 = (\(\(word \/[^;]+);/u)).replace("word / 8", "Math.floor(word / 8)"));
    assert.match(matrix, /packed\.store\(word,\s*sycl::multi_ptr<int8_t,/);
    for (const k of [ 64, 2048, 4096, 4160, 65536 ]) {
      for (const j of [ 0, 7, 8, 15, 1023, 131071 ]) {
        for (const r of [ 0, 4, k - 4 ]) {
          for (let part = 0; part < 4; part++) {
            const byte = packB(r + part, j, k), word = Math.floor(byte / 4);
            assert.ok(wordColumn(word, k) === j && wordRow(word, k) + byte % 4 === r + part);
          }
        }
      }
    }

    const innerOffset = scalar(extract(kernel, /const unsigned innerOffset = ([^;]+);/u));
    const aBase = scalar(extract(kernel, /aBand0\[r\] = Ap \+ ([^;]*aHalfOffset);/u)).replaceAll("band", "band0");
    const bIndex = extract(kernel, /bBand\[([^\]]+)\] \+ innerOffset\);/u);
    const bBase = scalar(extract(kernel, /bBand\[i\] = Bp \+ ([^;]+);/u)).replace(/\bi\b/gu, `(${bIndex})`);
    assert.equal(scalar(extract(kernel, /aBand1\[r\] = Ap \+ ([^;]+);/u)), "(band + 1) * k * 8 + aHalfOffset");
    assertMatches(kernel, [
      /a0\[r\] = esimd_ns::block_load<int8_t, AN>\(aBand0\[r\] \+ innerOffset\);/u,
      /a1\[r\] = esimd_ns::block_load<int8_t, AN>\(aBand1\[r\] \+ innerOffset\);/u,
      /#if defined\(__linux__\)\s+constexpr bool WholeBands = ER == 4 && FixedK > 0;\s+#else\s+constexpr bool WholeBands = false;/u,
      /bases\[r\] = reinterpret_cast<uintptr_t>\(aBand0\[r\]\)/u, /bases\[ER \+ i\] = reinterpret_cast<uintptr_t>\(bBand\[i\]\)/u,
      /addresses = bases \+ uintptr_t\(innerOffset\)/u,
      /uintptr_t\(addresses\[r\]\)\);\s+simd<int8_t, 2 \* AN> band = esimd_ns::block_load<int8_t, 2 \* AN>\(src\);/u,
      /uintptr_t\(addresses\[ER \+ 2 \* c \+ half\]\)\);\s+earlyB\[half\] = esimd_ns::block_load<int8_t, 256>\(src\);/u,
      /a0\[r\] = band\.template select<AN, 1>\(0\)\.read\(\);/u, /a1\[r\] = band\.template select<AN, 1>\(AN\)\.read\(\);/u,
    ]);
    const loadA = offset([ "band0", "k", "p", "aHalfOffset" ], `(${aBase}) + (${innerOffset})`);
    const loadB = offset([ "colBase", "c", "half", "k", "p" ], `(${bBase}) + (${innerOffset})`);
    const loadWhole = offset([ "band", "localId", "k", "p" ],
      `(${scalar(extract(kernel, /if constexpr \(WholeBands\) aBand0\[r\] = Ap \+ ([^;]+);/u)).replace("id.get_local_id(0)", "localId")}) + (${innerOffset})`);
    for (const k of [ 2048, 4096, 4160, 65536 ]) {
      for (const band of [ 0, 1, 65535 ]) {
        for (const p of [ 0, k - 32 ]) {
          for (const half of [ 0, 1 ]) {
            assert.equal(loadA(band, k, p, half * 128), (band * (k / 32) + p / 32) * 256 + half * 128);
            assert.equal(loadB(band, 1, half, k, p), ((2 * (band + 1) + half) * k + p) * 8);
          }
        }
      }
    }
    for (const k of [ 2048, 4096, 65536 ]) {
      for (const band of [ 0, 2, 65534 ]) {
        for (const p of [ 0, k - 32 ]) {
          for (const localId of [ 0, 1, 30, 31 ]) {
            assertRows([ 0, 1 ], (half) => assert.equal(loadWhole(band, localId, k, p) + half * 128, loadA(band + (localId & 1), k, p, half * 128)));
          }
        }
      }
    }

    const sourceColBase = offset([ "Cg", "EC" ], scalar(extract(kernel, /const int rowBase = [^,]+, colBase = ([^;]+);/u)).replaceAll("Columns", "EC"));
    const sourceRowBase = offset([ "Rg", "HT", "ER" ], scalar(extract(kernel, /const int rowBase = ([^,]+), colBase = /u)));
    const halfOffset = offset([ "localId" ], extract(kernel, /const size_t aHalfOffset = ([^;]*);/u).replace("id.get_local_id(0)", "localId"));
    assert.ok(halfOffset(0) === 0 && halfOffset(1) === 128);
    const preferredLocal = offset([ "ER" ], extract(kernel, /constexpr size_t preferredLocal = ([^;]*);/u));
    const selectLocal = offset([ "nWI", "preferredLocal" ], extract(kernel, /const size_t localSize = ([^;]*);/u));
    const localSize = (nWI, rows = 2) => selectLocal(nWI, preferredLocal(rows));
    const mapping = extract(kernel, /( {6}int Rg, Cg;[\s\S]*?) {6}const int rowBase/u)
      .replace("int Rg, Cg;", "let Rg, Cg;").replace("const int blk = wi / (BH * BW)", "const blk = Math.floor(wi / (BH * BW))")
      .replace("Rg = (blk / blocksW)", "Rg = Math.floor(blk / blocksW)").replace("intra / BW", "Math.floor(intra / BW)")
      .replace("Rg = wi / tilesW", "Rg = Math.floor(wi / tilesW)");
    const map = evalVm(`(wi,tilesH,tilesW,ER=2) => {
      const pearlhash_dpasw_block_rows=${Number(extract(kernel, /pearlhash_dpasw_block_rows = (\d+);/u))};
      const pearlhash_dpasw_block_columns=${Number(extract(kernel, /pearlhash_dpasw_block_columns = (\d+);/u))};
      const BH=${extract(kernel, /\bBH = ([^,;]*)[,;]/u)}, BW=${extract(kernel, /\bBW = ([^;]*);/u)};
      const blocked=${extract(kernel, /const bool blocked = ([^;]*);/u)}, blocksW=${extract(kernel, /const int blocksW = ([^;]*);/u)};
      ${mapping} return [Rg,Cg];
    }`);

    for (const columns of [ 1, 2 ]) {
      const tilesH = 64, tilesW = 64, n = tilesW * 16 * columns, count = tilesH * tilesW, local = localSize(count);
      assert.ok(n % (32 * columns) === 0 && (n + 16) % (32 * columns) !== 0 && local === 32);
      for (let item = 0; item < count; item += 2) {
        const [ row, column ] = map(item, tilesH, tilesW), [ partnerRow, partnerColumn ] = map(item + 1, tilesH, tilesW);
        assert.deepEqual([ partnerRow, partnerColumn ], [ row, column + 1 ]);
        assert.ok(halfOffset(item % local) === 0 && halfOffset((item + 1) % local) === 128);
        const colBase = sourceColBase(column, columns), partnerColBase = sourceColBase(partnerColumn, columns);
        const stride = 256, leftOffsets = [], rightOffsets = [];
        for (let c = 0; c < columns; c++) {
          assert.ok(colBase === column * columns && partnerColBase === (column + 1) * columns);
          for (let half = 0; half < 2; half++) {
            const left = loadB(colBase, c, half, 32, 0), right = loadB(partnerColBase, c, half, 32, 0);
            assert.ok(left === (2 * (colBase + c) + half) * stride && right === (2 * (partnerColBase + c) + half) * stride);
            leftOffsets.push(left); rightOffsets.push(right);
          }
        }
        const leftSet = new Set(leftOffsets), rightSet = new Set(rightOffsets);
        assert.ok(leftSet.size === 2 * columns && rightSet.size === 2 * columns && leftOffsets.every((o) => !rightSet.has(o)));
        [ ...leftOffsets, ...rightOffsets ].sort((a, b) => a - b).forEach((v, i) => assert.equal(v, (2 * colBase + i) * stride));
      }
    }

    for (const [ height = 0, width = 0, expectedLocal, rows = 2 ] of [
      [ 1, 2 ], [ 2, 6 ], [ 2, 16, 32 ], [ 2, 18, 2 ], [ 64, 64 ], [ 64, 128 ], [ 128, 64 ],
      [ 32, 128, 16, 4 ], [ 64, 256, 16, 4 ], [ 2, 16, 16, 4 ], [ 2, 8, 16, 4 ],
    ]) {
      const count = height * width, local = localSize(count, rows), seen = new Set();
      if (expectedLocal !== undefined) { assert.equal(local, expectedLocal); }
      for (let item = 0; item < count; item++) {
        const [ row, column ] = map(item, height, width, rows);
        assert.ok(row >= 0 && row < height && column >= 0 && column < width && !seen.has(row * width + column));
        seen.add(row * width + column);
        if (item % 2 === 0) {
          const [ nextRow, nextColumn ] = map(item + 1, height, width, rows);
          assert.ok(nextRow === row && nextColumn === column + 1 && (item % local & 1) === 0 && ((item + 1) % local & 1) === 1);
        }
      }
      assert.equal(seen.size, count);
    }

    let wrongHalf = 0, wrongPartner = 0;
    for (const [ rows, columns ] of [[ 2, 1 ], [ 2, 2 ], [ 4, 1 ]]) {
      const rowCount = 32 * rows, columnCount = 64 * columns;
      for (const [ inner, proofRank ] of [[ 2048, 128 ], [ 4096, 256 ]]) {
        const a = new Int8Array(rowCount * inner), b = new Int8Array(inner * columnCount);
        const packedA = new Int8Array(a.length), packedB = new Int8Array(b.length);
        for (let r = 0; r < rowCount; r++) {
          for (let idx = 0; idx < inner; idx++) {
            const v = (r * 37 + idx * 13 + (r ^ idx) * 3) % 255 - 127;
            a[r * inner + idx] = v; packedA[packA(r, idx, inner)] = v;
          }
        }
        for (let idx = 0; idx < inner; idx++) {
          for (let col = 0; col < columnCount; col++) {
            const v = (idx * 29 + col * 11 + (idx ^ col) * 5) % 255 - 127;
            b[idx * columnCount + col] = v; packedB[packB(idx, col, inner)] = v;
          }
        }
        for (let item = 0; item < 8; item++) {
          const [ rowGroup, columnGroup ] = map(item, 2, 4, rows), colBase = sourceColBase(columnGroup, columns);
          for (let tile = 0; tile < rows; tile++) {
            for (let c = 0; c < columns; c++) {
              const directFolds = new Uint32Array(inner / proofRank), packedFolds = new Uint32Array(directFolds.length);
              for (let row = 0; row < 16; row++) {
                for (let column = 0; column < 16; column++) {
                  const globalRow = sourceRowBase(rowGroup, 16, rows) + tile * 16 + row;
                  const globalColumn = (colBase + c) * 16 + column, band = Math.floor(globalRow / 8);
                  let direct = 0, packed = 0, duplicated = 0, unrelated = 0;
                  for (let idx = 0; idx < inner; idx += 32) {
                    const aOff = loadA(band, inner, idx, halfOffset(row % 8 < 4 ? 0 : 1));
                    const bOff = loadB(colBase, c, Math.floor(column / 8), inner, idx);
                    for (let step = 0; step < 32; step++) {
                      const left = packedA[aOff + row % 4 * 32 + step], right = packedB[bOff + Math.floor(step / 4) * 32 + column % 8 * 4 + step % 4];
                      assert.ok(left === a[globalRow * inner + idx + step] && right === b[(idx + step) * columnCount + globalColumn] && left !== undefined);
                      direct += left * right; packed += left * right;
                      duplicated += packedA[loadA(band, inner, idx, 0) + row % 4 * 32 + step] * right;
                      unrelated += packedA[loadA((band + 4) % 8, inner, idx, 0) + row % 8 * 32 + step] * right;
                    }
                    if ((idx + 32) % proofRank === 0) {
                      const fold = (idx + 32) / proofRank - 1;
                      directFolds[fold] ^= direct; packedFolds[fold] ^= packed;
                    }
                  }
                  assert.equal(packed, direct);
                  wrongHalf += Number(duplicated !== direct); wrongPartner += Number(unrelated !== direct);
                }
              }
              const directTranscript = new Uint32Array(16), packedTranscript = new Uint32Array(16);
              for (let fold = 0; fold < directFolds.length; fold++) {
                const slot = fold % 16;
                directTranscript[slot] = (directTranscript[slot] << 13 | directTranscript[slot] >>> 19) ^ directFolds[fold];
                packedTranscript[slot] = (packedTranscript[slot] << 13 | packedTranscript[slot] >>> 19) ^ packedFolds[fold];
              }
              assert.deepEqual(packedTranscript, directTranscript);
            }
          }
        }
      }
    }
    assert.ok(wrongHalf > 0 && wrongPartner > 0);
  });

  test("PearlHash paired dispatch, combined AOT ESIMD guards, and wide ESIMD K specialization preserve routing invariants", () => {
    const dispatch = readPearl("dispatch.inc"), route = readPearl("esimd-route.h"), kernel = readPearl("dpasw-search.inc");
    const pairedBody = route.match(/pearlhash_dpasw_route\([\s\S]*?return ([^;]*);/u)?.[1];
    const selectedBody = dispatch.match(/const bool use_dpasw = ([\s\S]*?);/u)?.[1];
    assert.ok(pairedBody && selectedBody);
    const paired = evalVm(`(esimd_allowed,dpas_width,dg2,rank) => ${pairedBody.replace("8u", "8")}`);
    const selected = selectedBody.replaceAll("sycl::backend::", "sycl.backend.").replaceAll("8u", "8");
    assertRows([
      { name: "Level Zero P128", backend: 1, portable: false, width: 8, rank: 128, expected: true },
      { name: "Level Zero P256", backend: 1, portable: false, width: 8, rank: 256, expected: true },
      { name: "unqualified OpenCL retains ordinary", backend: 2, portable: false, width: 8, rank: 128, expected: false },
      { name: "B580 width16", backend: 1, portable: false, width: 16, rank: 128, expected: false },
      { name: "non-DG2 width8", backend: 1, portable: false, width: 8, rank: 128, dg2: false, expected: false },
      { name: "portable path", backend: 1, portable: true, width: 8, rank: 128, expected: false },
      { name: "ordinary rank512", backend: 1, portable: false, width: 8, rank: 512, expected: false },
    ], (f) => assert.equal(evalVm(selected, {
      use_portable: f.portable, esimd_width: f.width, rank: f.rank, q: { get_backend: () => f.backend }, device: true,
      sycl: { backend: { ext_oneapi_level_zero: 1 }}, dpasw_esimd_device: () => f.dg2 !== false, pearlhash_dpasw_route: paired,
    }), f.expected, f.name));

    const guard = kernel.match(/^#if (defined\(PEARLHASH_ESIMD\)[^\n]*)$/mu)?.[1];
    assert.ok(guard);
    for (const [ name, esimd, standalone, expected ] of [
      [ "oneAPI main TU", true, false, true ], [ "combined standalone TU", true, true, false ],
      [ "combined main TU", false, false, false ], [ "portable TU", false, false, false ],
    ]) {
      assert.equal(evalVm(guard.replaceAll("defined(PEARLHASH_ESIMD)", String(esimd)).replaceAll("defined(MOM_PEARLHASH_ESIMD_TU)", String(standalone))), expected, name);
    }
    assert.doesNotMatch(kernel, /#if defined\(MOM_PEARLHASH_HAS_ESIMD\)/u);
    assertMatches(dispatch, [
      /#if defined\(PEARLHASH_ESIMD\)\s*\/\/[^\n]*\n\s*const bool use_dpasw/u,
      /#if defined\(PEARLHASH_ESIMD\)\s*if \(use_dpasw\)\s*compute_ab<true>/u,
      /#if defined\(PEARLHASH_ESIMD\)\s*if \(use_dpasw\)\s*\{\s*search_esimd_dpasw/u,
    ]);

    const branch = readPearl("esimd-search.inc").match(/if \(pearlhash_wide_pipeline_route\(width, rank, n\)\) \{([\s\S]*?)\n {4}\}/u)?.[1];
    assert.ok(branch);
    const body = branch.replace(/search_esimd_impl<16, 128, 4(?:, (\d+))?>\([^;]+\);/gu, (_, fixedK) => `return ${fixedK || 0};`);
    assert.doesNotMatch(body, /search_esimd_impl/u);
    const select = evalVm(`k => { ${body} }`);
    assertRows([[ 2048, 2048 ], [ 4096, 4096 ], [ 128, 0 ], [ 4160, 0 ], [ 8192, 0 ]], ([ k, exp ]) => assert.equal(select(k), exp));
  });

  const verifierPath = process.env["MOM_NODE_POWHASH_PATH"], device = process.env["MOM_PEARLHASH_CLAIM_DEVICE"];
  const skip = !verifierPath || !device ? "set MOM_NODE_POWHASH_PATH and MOM_PEARLHASH_CLAIM_DEVICE" : false;
  const [ m, n, k, rank ] = [ "M", "N", "K", "RANK" ].map((key, i) => Number(process.env["MOM_PEARLHASH_CLAIM_" + key] || [ 128, 128, 2048, 128 ][i]));
  if (![ m, n, k, rank ].every((v) => Number.isSafeInteger(v) && v > 0)) { throw new Error("Invalid PearlHash claim-test profile"); }

  test("PearlHash claim matches the independent verifier", { skip, timeout: 120000 }, async () => {
    if (!verifierPath || !device) { throw new Error("PearlHash claim test configuration is incomplete"); }
    const addonPath = process.env["MOM_NATIVE_PATH"] || path.join(__dirname, "..", "build", process.platform === "win32" ? "win" : "lin", "Release", "mom.node");
    const core = require(addonPath), powhash = require(path.resolve(verifierPath));
    const header = Buffer.alloc(76); header.writeUInt32LE(3, 0);
    const expectedFactor = 16 * 16 * Math.floor(k / rank) * 128;
    const baseTargetValue = ((1n << 256n) - 1n) / BigInt(expectedFactor);
    const baseTarget = Buffer.from(baseTargetValue.toString(16).padStart(64, "0"), "hex").reverse();
    const workerTarget = Buffer.from((baseTargetValue * BigInt(expectedFactor)).toString(16).padStart(64, "0"), "hex");

    let claim;
    await runWorker(core, {
      steps: [[ "job", {
        algo: "pearlhash", backend: process.env["MOM_PEARLHASH_CLAIM_BACKEND"] || "sycl",
        blob_hex: header.toString("hex"), dev: device, intensity: String(m),
        job_id: "claim-test", job_token: "claim-test", nonce: "0", noncebytes: "8",
        pearlhash_cert_version: "3", pearlhash_k: String(k), pearlhash_n: String(n), pearlhash_rank: String(rank),
        pool_id: "claim-test", target: workerTarget.toString("hex"), worker_id: "claim-test",
      }]],
      timeoutMs: 110000, timeoutMessage: "PearlHash claim timed out",
      onEvent(name, values, { close, fail, isClosed }) {
        if (name === "error") { fail(new Error(values["message"] || "PearlHash worker error")); } else if (name === "result" && !isClosed()) { claim = values; close(); }
      },
    });

    assert.ok(claim);
    const claimField = (name) => {
      if (typeof claim?.[name] !== "string") { throw new Error(`PearlHash claim omitted ${name}`); }
      return claim[name];
    };
    const proof = claimField("plain_proof"), jackpot = claimField("jackpot"), factor = Number(claimField("adjustment_factor"));
    assert.equal(Buffer.from(proof, "base64").toString("base64"), proof);
    assert.match(jackpot, /^[0-9a-f]{64}$/);
    assert.ok(Number.isInteger(factor) && factor > 0 && factor <= 0xffffffff);

    const verified = powhash.pearl_v3(header, proof, baseTarget);
    assert.equal(verified.valid, true, verified.error || "independent verifier rejected proof");
    assert.equal(verified.candidate, true, verified.error || "proof did not meet the target");
    assert.ok(jackpot === verified.jackpot.toString("hex") && factor === expectedFactor && factor === verified.config.adjustment_factor);
  });
});
