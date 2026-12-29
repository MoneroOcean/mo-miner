"use strict";

const {
  test, assert, fs, path, spawnSync, assertIncludes: assertIncludesAll, assertMatches, plainTempDir, read: source,
} = require("./common/host-test");
const { cppWarnings, extractCppBlock, spawnOk } = require("./common/cpp-source");

const clang = "clang++-21", llc = "llc-21";
const ptxas = process.env["MOM_PEARL_PTXAS"] || "/usr/local/cuda-12.9/bin/ptxas";
const available = (command) => spawnSync(command, [ "--version" ], { timeout: 5000 }).status === 0;
const needsLlvm = { skip: [ clang, llc ].every(available) ? false : "LLVM21 clang/llc unavailable" };
const assemblerAvailable = available(ptxas);
const syclDir = path.join(__dirname, "../sycl");
const layoutOffsets = `#include ${JSON.stringify(path.join(syclDir, "pearlhash/layout-offsets.h"))}`;
const includes = (...headers) => headers.map((name) => `#include <${name}>`).join("\n");
const matrix = source("sycl/nvidia-matrix.h"), tensor = source("sycl/pearlhash/tensor-search.inc");
const tensorBlock = (signature) => extractCppBlock(tensor, signature);
const directSearch = () => tensorBlock("static void search_tensor_direct(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m,");
const findMatch = (text, pattern, group = 0) => (pattern.exec(text) ?? assert.fail(String(pattern)))[group];
const extractLines = (text, patterns) => patterns.map((pattern) => findMatch(text, pattern)).join("\n");
const assertCount = (text, token, expected, label = token) => assert.equal(text.split(token).length - 1, expected, label);
const run = (command, argv) => spawnOk(command, argv, { encoding: "utf8", timeout: 30000, maxBuffer: 4 * 1024 * 1024 }, command).stdout;

function scratchDirectory(t, name) {
  const retained = process.env["MOM_PEARL_LOWERING_OUTPUT"];
  if (!retained) { return plainTempDir(t, "nvidia-tensor-" + name + "-"); }
  const output = path.resolve(retained + "-" + name);
  fs.mkdirSync(output, { mode: 0o700 });
  return output;
}

function compile(base, cppSource, flags, output = base) {
  fs.writeFileSync(base + ".cpp", cppSource);
  run(clang, [ "-std=c++17", ...flags, base + ".cpp", "-o", output ]);
}

function compileAndRun(t, name, cppSource, extraFlags = []) {
  const exe = path.join(scratchDirectory(t, name), name);
  compile(exe, cppSource, [ "-O2", ...cppWarnings, ...extraFlags ]);
  return run(exe, []);
}

function lowerToPtx(output, name, cppSource, version, sm) {
  const base = path.join(output, name), ir = base + ".ll", ptx = base + ".ptx";
  compile(base, cppSource, [ "-O3", "-S", "-emit-llvm", "-I", syclDir ], ir);
  fs.appendFileSync(ir, '\n!nvvm.annotations = !{!900}\n!900 = !{ptr @probe, !"kernel", i32 1}\n');
  run(llc, [ "--mtriple=nvptx64-nvidia-cuda", "--march=nvptx64", "--frame-pointer=none", "--mattr=+ptx" + version, "--mcpu=" + sm, "-O3", "-o", ptx, ir ]);
  const emitted = fs.readFileSync(ptx, "utf8");
  if (assemblerAvailable) { run(ptxas, [ "-arch=" + sm, ptx, "-o", base + ".cubin" ]); }
  return emitted;
}

function makeReflectionMocks({ version = 60, arch = 70, constExpr = false, sscp = true, includeAssert = false } = {}) {
  const header = `${includeAssert ? "#include <cassert>\n" : ""}#include <cstdint>\n#define MOM_SYCL_ADAPTIVECPP_CUDA\n#define MOM_TEST_NVIDIA_MATRIX_MOCK\n#define __acpp_if_target_sscp(...) ${sscp ? "__VA_ARGS__" : ""}\n`;
  const types = "template <class T, class U> T bit_cast(U x) { return __builtin_bit_cast(T, x); }\nstruct half { uint16_t bits; explicit half(int v) : bits(static_cast<uint16_t>(v)) {} };";
  if (!sscp) { return `${header}namespace sycl {\n${types}\n}\n`; }
  const q = constExpr ? "static constexpr" : "static";
  return `${header}${q} bool known = true;\n${q} int version = ${version}, arch = ${arch}, backend = 1, vendor = 1;\n` +
    'extern "C" bool __acpp_sscp_jit_reflect_knows_ptx_version() { return known; }\n' +
    `extern "C" int __acpp_sscp_jit_reflect_ptx_version() { ${constExpr ? "" : "assert(known); "}return version; }\n` +
    `namespace sycl {\n${types}\nnamespace AdaptiveCpp_jit {\nnamespace compiler_backend { constexpr int ptx = 1; }\nnamespace vendor_id { constexpr int nvidia = 1; }\n` +
    `namespace reflection_query {\nstruct compiler_backend { ${q} bool is_known() { return true; } ${q} int get() { return backend; } };\n` +
    `struct target_vendor_id { ${q} bool is_known() { return true; } ${q} int get() { return vendor; } };\n` +
    `struct target_arch { ${q} bool is_known() { return true; } ${q} int get() { return arch; } };\n}\n` +
    "template<class Q> bool knows() { return Q::is_known(); }\ntemplate<class Q> int reflect() { return Q::get(); }\n}\n}\n";
}

function blockCoverage(index, coordinates) {
  return `  std::vector<int> seen(static_cast<size_t>(blocks_h) * blocks_w);\n  for (uint32_t ${index} = 0; ${index} < blocks_h * blocks_w; ++${index}) {\n` +
    `${coordinates}\n    assert(block_row < blocks_h && block_col < blocks_w); ++seen[static_cast<size_t>(block_row) * blocks_w + block_col];\n  }\n  for (int count : seen) assert(count == 1);`;
}

function voltaFixture() {
  const kernel = tensorBlock("static void search_tensor_volta(sycl::queue& q, const Buffers& bb, const uint32_t seed,");
  const lane = extractLines(kernel, [ /const int warp_row = [^;]+;/, /const int octet = [^;]+;/ ]);
  const chunkStart = `${findMatch(tensor, /constexpr uint32_t kVoltaSubnormalStart = [^;]+;/)}\ntemplate <bool Subnormal> constexpr uint32_t chunk_start() { ${findMatch(kernel, /constexpr uint32_t start = [^;]+;/)} return start; }`;
  return { kernel, lane, chunkStart };
}

const constantsIn = (text) => (pattern) => Number(findMatch(text, pattern, 1));
function prmt(a, selector, filler) {
  let result = 0;
  for (let byte = 0; byte < 4; ++byte) {
    const idx = (selector >>> (4 * byte)) & 7;
    result |= (((idx < 4 ? a >>> (8 * idx) : filler >>> (8 * (idx - 4))) & 255) << (8 * byte));
  }
  return result >>> 0;
}

const signedProduct = `${includes("cassert", "cstdlib", "cstring", "numeric", "vector")}\n${layoutOffsets}\nconstexpr int k = 64;\n` +
  "static long product(const std::vector<int8_t>& a, const std::vector<int8_t>& b, size_t row, size_t col) {\n" +
  "  const auto first = a.begin() + row * k; return std::inner_product(first, first + k, b.begin() + col * k, 0L);\n}\n" +
  "static std::vector<int8_t> random_signed(size_t n) { std::vector<int8_t> v(n); for (auto& x : v) x = int8_t(std::rand() % 255 - 127); return v; }\n";

const reflectionMocks = makeReflectionMocks({ includeAssert: true });

test.describe("NVIDIA Tensor Core deferred JIT lowering", () => {
  test("SM 7.x tensor sources keep bounded rank, shared staging, converged barriers and uniform selection", () => {
    const dispatch = source("sycl/pearlhash/dispatch.inc"), pearl = source("sycl/pearlhash/pearlhash.cpp");
    const octopus = source("sycl/octopus/matrix-search.inc");
    assert.match(matrix, /: \[tile\] "l"\(reinterpret_cast<uintptr_t>\(tile\)\)\s*\\\n\s*: "memory"\)/);
    assertIncludesAll(tensorBlock("static bool pearlhash_tensor_search_supports(const Buffers& b, const int m, const int n,"), [
      "b.proof_rows == kSquareAxis", "b.proof_cols == kSquareAxis", "rank <= 1024",
      "rank % kPearlTensorDepth == 0", "k % rank == 0", "m % kPearlTensorBlock == 0", "n % kPearlTensorBlock == 0",
    ]);
    assert.match(pearl, /const bool tensor_search = st\.cuda_matrix && tuned_sycl && mom_is_cuda\(q\.get_device\(\)\) &&\s+\(turing_pair \|\| pearlhash_tensor_search_supports\(b, m, n, k, rank\)\);/);
    assertMatches(dispatch, [
      /const PearlTensorDirect tensor_direct =\s+tensor_search \? pearlhash_tensor_direct\(device, m, n, rank, cuda_dot_only\) : PearlTensorDirect::none;/,
      /if \(tensor_direct == PearlTensorDirect::turing\)\s+compute_ab<false, true>\(q, b, seed, m, n, k, rank, \/\*portable=\*\/true, \/\*keep_b=\*\/b\.fixed_b_reuse\);\s+else if \(tensor_direct == PearlTensorDirect::volta && b\.volta_half\)\s+compute_ab<false, false, true, true>\(q, b, seed, m, n, k, rank, \/\*portable=\*\/true\);\s+else if \(tensor_direct == PearlTensorDirect::volta\)\s+compute_ab<false, false, true>\(q, b, seed, m, n, k, rank, \/\*portable=\*\/true\);\s+else/,
      /else if \(rank == 128\)\s+compute_ab<false, true>\(/,
      /if \(tensor_search\) \{\s+search_tensor\(q, b, seed, m, n, k, rank, dbg, cuda_dot_only, tensor_direct\);/,
    ]);
    assertIncludesAll(extractCppBlock(source("sycl/pearlhash/pair-search.inc"), "static bool sycl_pair_enabled("),
      [ "!mom_is_cuda(device)", "m == shape.m && n == shape.n && k == shape.k && rank == shape.rank" ]);
    assertIncludesAll(pearl, [ '(backend == "auto" || backend == "sycl-native") && st.cuda_tensor', "native_requested = !sycl_pair &&", 'sycl_pair ? "sycl-native" : backend' ]);
    assertIncludesAll(extractCppBlock(dispatch, '  if (pair_dist8 && backend == "sycl-native")'), [
      "compute_ab<false, true>(q, b, seed, m, n, k, rank, /*portable=*/true, /*keep_b=*/b.fixed_b_reuse);",
      "search_sycl_pair<16384>(", "return PearlHashSearchBackend::sycl;",
    ]);
    assertCount(dispatch, "compute_ab<false, true>(", 3);
    assertCount(dispatch, "compute_ab<false, false, true>(", 1);
    assert.ok(dispatch.indexOf("const PearlTensorDirect tensor_direct") < dispatch.indexOf("if (tensor_direct == PearlTensorDirect::turing)"));

    const kernel = tensorBlock("static void search_tensor_shape(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m,");
    const selector = tensorBlock("static void search_tensor(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m,");
    assertMatches(selector, [
      /if \(direct == PearlTensorDirect::turing\) return search_tensor_direct\(q, bb, seed, m, n, k, rank, dbg\);\s+if \(direct == PearlTensorDirect::volta\) \{\s+if \(bb\.volta_half\) return search_tensor_volta_half\(q, bb, seed, m, n, k, rank, dbg\);\s+(?:\/\/[^\n]*\s+)*if \(rank <= kVoltaSubnormalRank && bb\.transcript && bb\.transcript_rows == 0\) \{\s+volta_terms\(q, bb, m, n, k, rank\);\s+return search_tensor_volta<true>\(q, bb, seed, m, n, k, rank, dbg, bb\.transcript\);\s+\}\s+return search_tensor_volta<false>\(q, bb, seed, m, n, k, rank, dbg, nullptr\);\s+\}\s+if \(dot_only\)\s+return search_tensor_shape<2, 2, true>\(/,
      /constexpr int wide = 2 \* kPearlTensorBlock;\s+const int sm = mom::nvidia::compute_capability\(q\.get_device\(\)\);\s+if \(sm == 75 && m % wide == 0 && n % wide == 0\)\s+return search_tensor_shape<4, 2, false, true, wide>\(q, bb, seed, m, n, k, rank, dbg\);/,
      /if \(direct == PearlTensorDirect::pascal_dp4a\)\s+return search_tensor_shape<4, 4, false, false, wide>\(q, bb, seed, m, n, k, rank, dbg\);/,
      /if \(sm == 70 && m % wide == 0 && n % wide == 0\)\s+return search_tensor_shape<2, 4, false, false, wide>\(q, bb, seed, m, n, k, rank, dbg\);/,
    ]);
    assert.ok(tensor.includes("constexpr int kVoltaSubnormalRank = 128;"));
    assertIncludesAll(tensorBlock("static void search_tensor_volta_half("), [
      "pearlhash_cuda_legacy_cache_block(64)", "replay_all || !mom::nvidia::mma_f16_k4_target() || (guard & (1u << 22)) != 0", "sycl::any_of_group(sg, inexact)",
    ]);
    const directSupports = tensorBlock("static PearlTensorDirect pearlhash_tensor_direct(const sycl::device& device, const int m,");
    assertIncludesAll(directSupports, [
      "#if defined(__linux__)", "if (dot_only) return PearlTensorDirect::none;",
      "if (sm == 75 && m % 128 == 0 && n % 256 == 0) return PearlTensorDirect::turing;",
      "if (sm == 70 && m % 128 == 0 && n % 128 == 0 && rank <= 256) return PearlTensorDirect::volta;",
    ]);
    assert.ok(!directSupports.includes("get_info<sycl::info::device::name>") && !selector.includes("get_info<sycl::info::device::name>"));
    assertIncludesAll(tensorBlock("static size_t pearlhash_volta_terms_words(const sycl::device& device, const int m, const int n,"), [
      "rank <= 0 || rank > kVoltaSubnormalRank || k % rank != 0 ||", "pearlhash_tensor_direct(device, m, n, rank, false) != PearlTensorDirect::volta",
    ]);
    assert.match(extractCppBlock(source("sycl/pearlhash/state.inc"), "static Buffers alloc_buffers(sycl::queue& q, int m, int n, int k, int rank, bool hip_jit = false,"),
      /#if defined\(MOM_SYCL_ADAPTIVECPP_CUDA\)\s+(?:\/\/[^\n]*\s+)*if \(const size_t words = pearlhash_volta_terms_words\(device, m, n, k, rank\);\s+words && !b\.transcript && !b\.volta_half &&\s+pearlhash_optional_allocation_fits\(capacity, counts, static_cast<uint64_t>\(words\) \* sizeof\(uint32_t\)\)\)\s+b\.transcript = alloc_optional<uint32_t>\(q, words\);\s+#endif\s+return b;/);

    const direct = directSearch();
    assert.ok(!direct.includes("local_accessor") && !direct.includes("group_barrier") && !direct.includes("upper ? folded[count / 2 + i] : folded[i]"));
    assertIncludesAll(direct, [
      "constexpr int group_rows = 128, group_cols = 256, group_size = 256, TC = 4;", "uint32_t acc[4][4][8] = {};",
      "const uint32_t fa[2] = {a[i].w[2 * half], a[i].w[2 * half + 1]};", "const uint32_t fb[2] = {b[j].w[half], b[j].w[2 + half]};",
      "mom::nvidia::wmma_mma_s8(acc[i][j], fa, fb);", "packet[i] = words[base + static_cast<size_t>(p) * 128 + i * 32];",
      "const int next = p + 2 < packets ? p + 2 : p + 1;", "keep = low ^ ((low ^ high) & upper);", "checksum.fetch_add(tile_mix(tile_row, tile_col, words));",
    ]);
    assert.ok(tensor.includes("if (sm == 61 && m % 128 == 0 && n % 128 == 0) return PearlTensorDirect::pascal_dp4a;"));
    assert.ok(dispatch.includes("compute_ab<false, false, false, false, true>(q, b, seed, m, n, k, rank, /*portable=*/true, b.fixed_b_reuse);"));
    assert.ok(selector.includes("search_tensor_shape<2, 2>(q, bb, seed, m, n, k, rank, dbg);"));
    assertIncludesAll(kernel, [
      "const bool s8 = !DotOnly && mom::nvidia::wmma_s8_target();", "const bool f16 = !DotOnly && !s8 && !CompactInt8 && mom::nvidia::wmma_f16_target();",
      "mom::nvidia::wmma_grid<TR, TC>(s8, partial, a_ref, b_ref);", "mom::nvidia::dot4_s8<true>(",
      "constexpr bool paired_fold = TR == 4 && TC == 4 && Block == 128;",
      "constexpr int shared_words = CompactInt8 ? panel_words : paired_fold ? 4 * pascal_panel : 2 * panel_words;",
      "sycl::local_accessor<uint32_t, 1> shared(sycl::range<1>(shared_words + 8), h);", "(reinterpret_cast<uintptr_t>(base) + 31) & ~static_cast<uintptr_t>(31)",
    ]);
    const barriers = (code) => code.split("sycl::group_barrier(it.get_group());").length - 1;
    const seed = extractCppBlock(kernel, "      if (paired_fold) {"), stages = extractCppBlock(kernel, "      for (int stage = 0; stage < stages; ++stage) {");
    assert.ok(seed.includes("pearl_shared_store4(a_tiles + local * 4, PearlWords4{});") && barriers(seed) === 2 && barriers(stages) === 2 && barriers(kernel) === 4);
    assert.ok(stages.includes("const int shift = paired_fold ? (stage & 1) * 2 * side * 4 * tile_words : 0;"));
    assertCount(stages, "if (!paired_fold) sycl::group_barrier(it.get_group());", 1);
    assert.ok(!tensor.includes("__builtin_trap") && !matrix.includes("__builtin_trap"));

    const gemm = extractCppBlock(octopus, "static sycl::event native_gemm_wmma(sycl::queue& queue, const int8_t* const a,");
    assertIncludesAll(gemm, [ "const bool s8 = mom::nvidia::wmma_s8_target();", "mom::nvidia::s8x4_to_f16x2(",
      "mom::nvidia::wmma_grid<warp_tiles, warp_tiles>(", "mom::nvidia::wmma_store_m16n16k16_f32(" ]);
    assertCount(gemm, "sycl::group_barrier(item.get_group());", 2);
  });

  test("Actual reflection predicates fail closed and split SM70+ PTX60+ from SM75+ PTX63+", needsLlvm, (t) => {
    compileAndRun(t, "reflection", reflectionMocks + `#include "nvidia-matrix.h"
int main() {
  using namespace mom::nvidia;
  for(int sm = 69; sm <= 80; ++sm) for(int ptx = 59; ptx <= 66; ++ptx) {
    arch = sm; version = ptx;
    const bool s8 = wmma_s8_target(), f16 = !s8 && wmma_f16_target();
    assert(s8 == (sm >= 75 && ptx >= 63) && mma_f16_k4_target() == (sm >= 70 && ptx >= 64) && f16 == (sm >= 70 && ptx >= 60 && !s8));
  }
  arch = 75; version = 63; known = false; assert(!wmma_f16_target() && !wmma_s8_target());
  known = true; backend = 0; assert(!wmma_f16_target() && !wmma_s8_target());
  backend = 1; vendor = 0; assert(!wmma_f16_target() && !wmma_s8_target());
}\n`, [ "-Wno-unused-parameter", "-I", syclDir ]);
  });

  test("Actual block swizzle covers every block once and cache admission rejects malformed overrides", needsLlvm, (t) => {
    const swizzle = extractLines(tensor, [
      /const uint32_t g = static_cast<uint32_t>\(it\.get_group\(0\)\), area = super \* super;/,
      /const uint32_t block_row = [^;]+;/, /const uint32_t block_col = [^;]+;/,
    ]);
    const admission = extractLines(tensor, [
      /uint32_t super = static_cast<uint32_t>\(pearlhash_cuda_legacy_cache_block\(\) \/ side\);/,
      /if \(super < 2 \|\| blocks_h % super != 0 \|\| blocks_w % super != 0\)\s+super = 1;/,
      /const uint32_t supers_w = blocks_w \/ super;/,
    ]);
    compileAndRun(t, "contract", `${includes("cassert", "cerrno", "cstdint", "cstdlib", "initializer_list", "limits", "vector")}
${extractCppBlock(source("sycl/lib-internal.h"), "inline bool mom_parse_env_ulong(const char* const name, unsigned long& out)")}
${tensorBlock("static int pearlhash_cuda_legacy_cache_block(")}
static void set(const char* v) {
#ifdef _WIN32
  _putenv_s("MOM_PEARLHASH_CU_BLK", v ? v : "");
#else
  if(v) setenv("MOM_PEARLHASH_CU_BLK", v, 1); else unsetenv("MOM_PEARLHASH_CU_BLK");
#endif
}
struct Item { uint32_t group; uint32_t get_group(int) const { return group; } };
static void cover(uint32_t blocks_h, uint32_t blocks_w, const int side) {
${admission}
${blockCoverage("group", "    const Item it{group};\n" + swizzle)}
}
int main() {
  set(nullptr);
#if defined(__linux__)
  assert(pearlhash_cuda_legacy_cache_block() == 16 && pearlhash_cuda_legacy_cache_block(64) == 64);
#else
  assert(pearlhash_cuda_legacy_cache_block() == 0);
#endif
  for(const char* v : {"", "-1", "+1", " 64", "64x", "2147483648", "999999999999999999999999999"}) { set(v); assert(pearlhash_cuda_legacy_cache_block() == 0); }
  set("0"); assert(pearlhash_cuda_legacy_cache_block() == 0 && pearlhash_cuda_legacy_cache_block(64) == 0);
  set("16"); assert(pearlhash_cuda_legacy_cache_block(64) == 16);
  set("64"); assert(pearlhash_cuda_legacy_cache_block() == 64);
  for (const char* v : {"16", "8", "4", "0", "12", "64"}) {
    set(v);
    for (int side : {4, 8}) for (uint32_t h : {1u, 4u, 8u, 12u, 32u}) for (uint32_t w : {1u, 4u, 6u, 16u, 32u}) cover(h, w, side);
  }
}\n`);
  });

  test("Actual Turing strip raster covers every block once and its pair counter folds where the modulo did", needsLlvm, (t) => {
    const direct = directSearch();
    assert.ok(direct.includes("if (++pairs != pairs_per_rank) continue;\n        pairs = 0;"));
    compileAndRun(t, "turing-raster", `${includes("cassert", "cstddef", "cstdint", "vector")}
static void cover(const uint32_t blocks_h, const uint32_t blocks_w) {
${findMatch(direct, /const uint32_t strip_shift = [^;]+;/)}
${blockCoverage("g", extractLines(direct, [ /const uint32_t within = [^;]+;/, /const uint32_t block_col = [^;]+;/ ]))}
}
static void fold_points(const int packets, const int packets_per_rank) {
${extractLines(direct, [ /int pairs = 0;/, /const int pairs_per_rank = [^;]+;/ ])}
  for (int p = 0; p < packets; p += 2) {
    const bool fold = ++pairs == pairs_per_rank; if (fold) pairs = 0;
    assert(fold == ((p + 2) % packets_per_rank == 0));
  }
}
int main() {
  for (uint32_t h : {1u, 3u, 8u, 64u, 512u}) for (uint32_t w : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 256u}) cover(h, w);
  for (int rank : {64, 128, 256, 512}) for (int chunks : {1, 2, 3, 64}) fold_points(rank * chunks / 32, rank / 32);
}\n`);
  });

  test("Actual packed K32 offsets feed the register-direct WMMA fragments the exact Turing product", needsLlvm, (t) => {
    compileAndRun(t, "direct-fragments", `${signedProduct}
int main() {
  constexpr int packets = k / 32;
  auto a = random_signed(64 * k), b = random_signed(64 * k);
  std::vector<int8_t> pa(64 * k), pb(64 * k);
  for (size_t row = 0; row < 64; ++row) for (size_t d = 0; d < k; ++d) {
    pa[nvidia_vector128_offset<true>(row, d, k)] = a[row * k + d];
    pb[nvidia_vector128_offset<false>(row, d, k)] = b[row * k + d];
  }
  const auto byte = [](const std::vector<int8_t>& m, int p, int g, int t, int w, int x) { return int(m[((size_t(p) * 128 + g * 32 + t) * 16) + w * 4 + x]); };
  long c[64][64] = {};
  for (int p = 0; p < packets; ++p) for (int half = 0; half < 2; ++half) for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
    for (int fa = 0; fa < 2; ++fa) for (int fb = 0; fb < 2; ++fb) for (int t = 0; t < 32; ++t) for (int e = 0; e < 2; ++e) {
      const int row = t / 4, col = 2 * (t % 4) + e; long sum = 0;
      for (int q = 0; q < 4; ++q) for (int x = 0; x < 4; ++x)
        sum += byte(pa, p, i, 4 * row + q, 2 * half + fa, x) * byte(pb, p, j, 4 * col + q, fb ? 2 + half : half, x);
      c[16 * i + 8 * fa + row][16 * j + 8 * fb + col] += sum;
    }
  for (int r = 0; r < 64; ++r) for (int col = 0; col < 64; ++col) assert(c[r][col] == product(a, b, r, col));
}\n`);
  });

  test("Actual fragment, grid, conversion, and SM61 DP4A helpers lower through SSCP at their PTX floors", needsLlvm, (t) => {
    const output = scratchDirectory(t, "lowering");
    for (const [ type, version, arch ] of [[ "f16", 60, 70 ], [ "f16", 63, 70 ], [ "f16", 64, 70 ], [ "s8", 63, 75 ]]) {
      const s8 = type === "s8", sm = "sm_" + arch, name = s8 ? type : type + "-" + version;
      const emitted = lowerToPtx(output, name, makeReflectionMocks({ version, arch, constExpr: true }) + `#include "nvidia-matrix.h"
extern "C" void probe(uint32_t *d, const uint32_t *a0, const uint32_t *a1, const uint32_t *b0, const uint32_t *b1, uint32_t word, uint32_t *halves) {
  uint32_t acc[2][2][8];
  for (int i = 0; i < 32; ++i) acc[i / 16][i / 8 % 2][i % 8] = d[i];
  const uint32_t* const a[2] = {a0, a1}; const uint32_t* const b[2] = {b0, b1};
  mom::nvidia::wmma_grid<2, 2>(${s8}, acc, a, b);
  mom::nvidia::mma_m8n8k4_f16(acc[0][0], a0[0], a0[1], b0[0], b0[1]);
  for (int i = 0; i < 32; ++i) d[i] = acc[i / 16][i / 8 % 2][i % 8];
  mom::nvidia::s8x4_to_f16x2(word, halves[0], halves[1]);
}\n`, version, sm);
      assertIncludesAll(emitted, [ ".target " + sm, ".version " + (version / 10).toFixed(1) ]);
      assert.ok(!emitted.includes(".local"));
      const tile = version >= 63 ? "sync.aligned.m16n16k16" : "sync.m16n16k16", prod = s8 ? "s32.s8.s8.s32" : "f32.f32";
      assertCount(emitted, `wmma.load.a.${tile}.row.shared.${type}`, 2);
      assertCount(emitted, `wmma.load.b.${tile}.col.shared.${type}`, 2);
      assertCount(emitted, `wmma.mma.${tile}.row.col.${prod}`, 4);
      if (s8) { assert.ok(!emitted.includes(".f16 ")); continue; }
      assert.equal(emitted.includes("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"), version >= 64);
      assert.ok(emitted.includes("cvta.to.shared.u64") && !emitted.includes(".s8"));
      assertMatches(emitted, [ /sub\.rn\.f16x2 %r\d+, l, bias;/, /sub\.rn\.f16x2 %r\d+, h, bias;/ ]);
    }

    const pascal = lowerToPtx(output, "pascal-dot", reflectionMocks + `#include "nvidia-dot.h"
extern "C" void probe(uint32_t* out, uint32_t a, uint32_t b, uint32_t accumulator) { arch = 61; *out = mom::nvidia::dot4_s8<true>(a, b, accumulator); }\n`, 75, "sm_61");
    assert.ok(pascal.includes(".target sm_61") && !/\b(?:wmma|mma)\./.test(pascal) && !pascal.includes("mul.lo.s32"));
    assertCount(pascal, "dp4a.s32.s32", 1);
  });

  test("Actual Volta K16 slabs feed the register-direct FP16 WMMA fragments the exact product", needsLlvm, (t) => {
    const { kernel, lane, chunkStart } = voltaFixture();
    const fragment = extractLines(kernel, [ "a_row", "b_col", "a_word", "b_word" ].map((n) => new RegExp(`const size_t ${n} = [^;]+;`)));
    assertIncludesAll(kernel, [
      "raw_a[i] = words_a[a_word + static_cast<size_t>(s) * 64 + i * 16];", "raw_b[j] = words_b[b_word + static_cast<size_t>(s) * 64 + j * 16];",
      "mom::nvidia::s8x4_to_f16x2(word.w[w] ^ 0x80808080u, fragment[2 * w], fragment[2 * w + 1]);",
      "mom::nvidia::wmma_mma_f16(acc[i][j], fa[i], fb[j]);", "cell[e] += bits - start;", "bits = start;",
    ]);
    assert.ok(!kernel.includes("local_accessor") && !kernel.includes("group_barrier"));
    compileAndRun(t, "volta-fragments", `${signedProduct}\n${chunkStart}\nconstexpr uint32_t start = chunk_start<false>();
template <int TR, int TC> static void check() {
  constexpr int Block = 128, side = Block / 16, warp_cols = side / TC, m = 256, n = 128, steps = k / 16;
  auto a = random_signed(size_t(m) * k), b = random_signed(size_t(n) * k);
  std::vector<int8_t> pa(a.size()), pb(b.size());
  for (size_t row = 0; row < m; ++row) for (size_t d = 0; d < k; ++d) pa[volta_k16_offset(row, d, k)] = int8_t(a[row * k + d] ^ kVoltaK16Bias);
  for (size_t col = 0; col < n; ++col) for (size_t d = 0; d < k; ++d) pb[volta_k16_offset(col, d, k)] = int8_t(b[col * k + d] ^ kVoltaK16Bias);
  const auto element = [](const std::vector<int8_t>& packed, size_t word, int d) { return int(int8_t(uint8_t(packed[word * 16 + d]) ^ 0x80)); };
  for (uint32_t block_row = 0; block_row < m / Block; ++block_row) for (int warp = 0; warp < side * side / (TR * TC); ++warp)
    for (int i = 0; i < TR; ++i) for (int j = 0; j < TC; ++j) {
      const uint32_t block_col = 0; const size_t row_base = size_t(block_row) * Block, col_base = size_t(block_col) * Block;
      int tile_a[16][16], tile_b[16][16]; long d[16][16] = {};
      for (int s = 0; s < steps; ++s) {
        bool seen_a[16] = {}, seen_b[16] = {};
        for (int lane = 0; lane < 32; ++lane) {
${lane}\n${fragment}
          const int ra = (octet & 1) * 8 + quad, cb = (octet >> 1) * 8 + quad;
          for (int x = 0; x < 16; ++x) {
            const int va = element(pa, a_word + size_t(s) * 64 + i * 16, x), vb = element(pb, b_word + size_t(s) * 64 + j * 16, x);
            if (seen_a[ra]) assert(tile_a[ra][x] == va);
            if (seen_b[cb]) assert(tile_b[cb][x] == vb);
            tile_a[ra][x] = va, tile_b[cb][x] = vb;
          }
          seen_a[ra] = seen_b[cb] = true; (void)warp_col;
        }
        for (int r = 0; r < 16; ++r) assert(seen_a[r] && seen_b[r]);
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) for (int x = 0; x < 16; ++x) d[r][c] += long(tile_a[r][x]) * tile_b[c][x];
      }
      const int warp_row = warp / warp_cols * TR, warp_col = warp % warp_cols * TC;
      for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c)
        assert(d[r][c] == product(a, b, row_base + size_t(warp_row + i) * 16 + r, col_base + size_t(warp_col + j) * 16 + c));
    }
}
int main() {
  check<4, 2>(); assert(256L * 127 * 127 < (1L << 22));
  for (long p = -(1L << 22) + 1; p < (1L << 22); p += 997) {
    const float sum = 12582912.0f + float(p); uint32_t bits; std::memcpy(&bits, &sum, sizeof(bits)); assert(int32_t(bits - start) == p);
  }
}\n`);
  });

  test("Volta subnormal chunks, their terms and the SASS accumulator layout give the exact cells up to rank 128", needsLlvm, (t) => {
    const { kernel, lane, chunkStart } = voltaFixture();
    const pass = tensorBlock("static void volta_terms(sycl::queue& q, const Buffers& B, const int m, const int n,");
    const termsWords = findMatch(tensorBlock("static size_t pearlhash_volta_terms_words(const sycl::device& device, const int m, const int n, const int k,"), /return \([^;]+;/);
    const rank = findMatch(tensor, /constexpr int kVoltaSubnormalRank = [^;]+;/);
    const terms = extractLines(kernel, [ /a_term = [^;]+;/, /b_term = [^;]+;/ ]), at = findMatch(kernel, /const uint32_t\* const at = [^;]+;/);
    const rowTerm = findMatch(kernel, /row_term\[i\]\[r\] = [^;]+;/), colTerm = findMatch(kernel, /col_term\[j\]\[c\] = [^;]+;/), add = findMatch(kernel, /cells\[t\]\[e\] \+=[^;]+;/);
    const setup = extractLines(pass, [ /const size_t rows = [^;]+;/, /const uint32_t offset = [^;]+;/ ]);
    const opening = "MOM_SYCL_KERNEL_ARGS_RESTRICT {", body = pass.slice(pass.indexOf(opening) + opening.length, pass.lastIndexOf("});"));
    assert.ok(body.includes("out[index] = (is_a ? offset : 0u) - 128u * total;"));
    assert.ok(kernel.includes("mom::nvidia::u8x4_to_f16x2_subnormal(word.w[w], fragment[2 * w], fragment[2 * w + 1]);"));
    const flat = kernel.replace(/\/\/[^\n]*/g, "").replace(/\s+/g, " ");
    const loop = "reset(); } load_terms(0); for (int i = 0; i < steps_per_chunk; ++i) step(s++); add_chunk(); for (int chunk = 1; chunk < chunks; ++chunk) { load_terms(chunk); reset(); step(s++); fold(chunk - 1); for (int i = 1; i < steps_per_chunk; ++i) step(s++); add_chunk(); } fold(chunks - 1);";
    assert.ok(flat.includes(loop));
    const offsetWarps = "if (((warp ^ warp >> 2) & 1) != 0) {", late = flat.slice(flat.indexOf(offsetWarps), flat.indexOf(loop));
    assert.ok(late.startsWith(offsetWarps) && flat.split(offsetWarps).length === 2);
    const multiply = "for (int t = 0; t < tiles / 2; ++t) mom::nvidia::wmma_mma_f16(acc[t / TC][t % TC], fa[t / TC], fb[t % TC]);";
    assertIncludesAll(late, [ "for (int j = 0; j < TC; ++j) convert(fb[j], raw_b[j]);", "for (int i = 0; i < TR; ++i) convert(fa[i], raw_a[i]);", multiply ]);
    assert.ok(!/\b(?:load|step|fold|add_chunk|load_terms)\(|\bs\b|cells|transcript/.test(late));
    assert.ok(late.trimEnd().endsWith([ multiply, "uint32_t mix = 0;", "#pragma unroll for (int i = 0; i < TR; ++i)", "#pragma unroll for (int j = 0; j < TC; ++j)",
      "#pragma unroll for (int e = 0; e < 8; ++e) mix ^= acc[i][j][e];", "const auto kept = reinterpret_cast<uintptr_t>(",
      "reinterpret_cast<const uint32_t*>(reinterpret_cast<const PearlWords4*>(B.Ap) + a_word) + (mix & 3));", "__acpp_if_target_sscp(",
      'if (mom::nvidia::wmma_f16_target()) asm volatile("prefetch.global.L1 [%0];\\n" : : "l"(kept));)' ].join(" ")));
    assert.ok(kernel.includes("if (tile_wins(words, B.cA, B.target, jackpot, /*unroll_rounds=*/Subnormal)) {") && kernel.split("tile_wins(").length === 2);
    assert.ok(source("sycl/pearlhash/matrix.inc").includes("pearlhash_b3::b3_keyed_64_words(tr, key, jackpot, unroll_rounds);") &&
      source("sycl/pearlhash/blake3.inc").includes("B3_KEYED | B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, compressed, unroll_rounds);") &&
      /if \(unroll_rounds\) \{\s*#if [^\n]+\s*#pragma unroll\s*#endif\s*for \(unsigned r = 0; r < 7; \+\+r\) b3_round\(st, m, r\);/.test(source("sycl/blake3-device.inc")));
    const isLate = (w) => ((w ^ w >> 2) & 1) !== 0;
    for (let w = 0; w < 4; ++w) { assert.ok(isLate(w) !== isLate(w + 4) && isLate(2 * w) !== isLate(2 * w + 1)); }

    compileAndRun(t, "volta-subnormal", `${includes("array", "cassert", "cmath", "cstddef", "cstdint", "cstring", "random", "utility", "vector")}
${rank}\n${chunkStart}\n${tensorBlock("struct alignas(16) PearlWords4")};\n${tensorBlock("static inline PearlWords4 pearl_shared_load4(const uint32_t* source)")}\n${layoutOffsets}
static size_t terms_words(const int m, const int n, const int k, const int rank) { ${termsWords} }
static void terms_pass(std::vector<uint32_t>& buffer, const uint8_t* const ap, const uint8_t* const bp, const int m, const int n, const int k, const int rank) {
  uint32_t* const out = buffer.data(); ${setup} assert(words == buffer.size());
  for (size_t next = 0; next < words; ++next) { const std::array<size_t, 1> id{next}; ${body} }
}
static std::pair<int, int> cell_of(const int l, const int e, const bool swap) {
  int r3 = (l >> 4) * 4, r2 = (l >> 2) & 3, r0 = (r3 & 4) | ((l & 3) & ~4), r5 = r2 * 8;
  r2 >>= 1, r3 = r0 & 2, r0 &= 5, r2 = r2 * 8 + r3, r5 = (r5 & 8) | (r0 & ~8);
  static constexpr int bytes[2][8] = {{0x00, 0x04, 0x80, 0x84, 0x10, 0x14, 0x90, 0x94}, {0x00, 0x04, 0x10, 0x14, 0x80, 0x84, 0x90, 0x94}};
  const int el = r5 * 16 + r2 + bytes[swap][e] / 4; return {el / 16, el % 16};
}
static long check(const std::vector<uint8_t>& ua, const std::vector<uint8_t>& ub, const int rank, const int chunks, const bool swap) {
  constexpr int Block = 128, side = Block / 16, TR = 4, TC = 2, tiles = TR * TC, warp_cols = side / TC;
  constexpr uint32_t start = chunk_start<true>(); const int m = Block, n = Block, k = rank * chunks;
  std::vector<PearlWords4> slab_a(size_t(m) * k / 16), slab_b(size_t(n) * k / 16);
  auto* pa = reinterpret_cast<uint8_t*>(slab_a.data()); auto* pb = reinterpret_cast<uint8_t*>(slab_b.data());
  for (size_t row = 0; row < size_t(m); ++row) for (size_t d = 0; d < size_t(k); ++d) {
    pa[volta_k16_offset(row, d, k)] = ua[row * k + d]; pb[volta_k16_offset(row, d, k)] = ub[row * k + d];
  }
  const size_t term_rows = size_t(m) + size_t(n), row_base = 0, col_base = 0;
  std::vector<uint32_t> buffer(terms_words(m, n, k, rank)); terms_pass(buffer, pa, pb, m, n, k, rank);
  const uint32_t* const terms = buffer.data(); long wrong = 0;
  for (int warp = 0; warp < side * side / tiles; ++warp) for (int lane = 0; lane < 32; ++lane) {
    size_t a_term, b_term; ${lane}\n${terms} (void)quad;
    uint32_t cells[tiles][8] = {}, acc[TR][TC][8], row_term[TR][2], col_term[TC][4];
    for (int chunk = 0; chunk < chunks; ++chunk) {
      for (int i = 0; i < TR; ++i) for (int j = 0; j < TC; ++j) for (int e = 0; e < 8; ++e) {
        const auto [r, c] = cell_of(lane, e, swap);
        const size_t row = size_t(warp_row + i) * 16 + r, col = size_t(warp_col + j) * 16 + c; uint64_t p = 0;
        for (int x = chunk * rank; x < (chunk + 1) * rank; ++x) p += uint64_t(ua[row * k + x]) * ub[col * k + x];
        assert((uint64_t{1} << 23) + p < (uint64_t{1} << 24));
        const float value = std::ldexp(float((uint64_t{1} << 23) + p), -48);
        std::memcpy(&acc[i][j][e], &value, sizeof(value)); assert(acc[i][j][e] == start + p);
      }
      ${at}
      for (int i = 0; i < TR; ++i) for (int r = 0; r < 2; ++r) ${rowTerm}
      for (int j = 0; j < TC; ++j) for (int c = 0; c < 4; ++c) ${colTerm}
      for (int t = 0; t < tiles; ++t) for (int e = 0; e < 8; ++e) ${add}
      for (int t = 0; t < tiles; ++t) for (int e = 0; e < 8; ++e) {
        const auto [r, c] = cell_of(lane, e, swap);
        const size_t row = size_t(warp_row + t / TC) * 16 + r, col = size_t(warp_col + t % TC) * 16 + c; int64_t exact = 0;
        for (int x = 0; x < (chunk + 1) * rank; ++x) exact += int64_t(int8_t(ua[row * k + x] ^ 0x80)) * int8_t(ub[col * k + x] ^ 0x80);
        wrong += cells[t][e] != uint32_t(exact);
      }
    }
  }
  return wrong;
}
int main() {
  static_assert(chunk_start<true>() == 0x33000000u && chunk_start<false>() == 0x4B400000u);
  static_assert(255L * 255 * kVoltaSubnormalRank < (1L << 23) && 255L * 255 * 2 * kVoltaSubnormalRank >= (1L << 23));
  const int rank = kVoltaSubnormalRank, chunks = 3, size = 128 * rank * chunks;
  std::mt19937 random(7); std::vector<uint8_t> a(size), b(size);
  for (auto& v : a) v = uint8_t(random());
  for (auto& v : b) v = uint8_t(random());
  assert(check(a, b, rank, chunks, false) == 0 && check(a, b, rank, chunks, true) > 0);
  for (const int x : {0xFF, 0x00}) for (const int y : {0xFF, 0x00, 0x80}) {
    std::vector<uint8_t> ca(size, uint8_t(x)), cb(size, uint8_t(y));
    assert(check(ca, cb, rank, chunks, false) == 0 && check(cb, ca, rank, chunks, false) == 0);
  }
}\n`);
  });

  test("The int8-to-FP16 and u8-to-FP16-subnormal byte-permute conversions and fallback are exact for every byte", needsLlvm, (t) => {
    const s8Const = constantsIn(extractCppBlock(matrix, "[[gnu::always_inline]] inline void s8x4_to_f16x2(const uint32_t word, uint32_t& low,"));
    const bias = s8Const(/mov\.b32 bias, (0x[0-9a-f]+);/);
    const s8Low = s8Const(/prmt\.b32 l, %2, 0x64646464, (0x[0-9a-f]+);/), s8High = s8Const(/prmt\.b32 h, %2, 0x64646464, (0x[0-9a-f]+);/);
    const half = (bits) => {
      const exp = (bits >> 10) & 31, mant = bits & 1023, sign = bits & 0x8000 ? -1 : 1;
      assert.ok(exp > 0 && exp < 31);
      return sign * (1 + mant / 1024) * 2 ** (exp - 15);
    };
    const signed = (v) => ((v + 128) & 255) - 128;
    const packWord = (elems) => elems.reduce((packed, v, i) => packed | ((v & 255) << (8 * i)), 0) >>> 0;
    for (let x = -128; x < 128; ++x) {
      const elems = [ x, signed(x + 1), signed(x + 85), signed(x + 170) ], word = (packWord(elems) ^ 0x80808080) >>> 0;
      elems.forEach((el, i) => {
        const shift = 16 * (i % 2), sel = i < 2 ? s8Low : s8High;
        assert.equal(half((prmt(word, sel, 0x64646464) >>> shift) & 0xffff) - half((bias >>> shift) & 0xffff), el);
      });
    }

    const u8Const = constantsIn(extractCppBlock(matrix, "[[gnu::always_inline]] inline void u8x4_to_f16x2_subnormal(const uint32_t word,"));
    const u8Low = u8Const(/prmt\.b32 %0, %2, 0, (0x[0-9a-f]+);/), u8High = u8Const(/prmt\.b32 %1, %2, 0, (0x[0-9a-f]+);/);
    const stdout = compileAndRun(t, "subnormal-permute", `#include <cstdio>\n${makeReflectionMocks({ sscp: false })}#include "nvidia-matrix.h"
int main() {
  for (uint32_t u = 0; u < 256; ++u) {
    const uint32_t word = u | ((u + 1) & 255) << 8 | ((u + 85) & 255) << 16 | ((u + 170) & 255) << 24;
    uint32_t low = 0, high = 0; mom::nvidia::u8x4_to_f16x2_subnormal(word, low, high); std::printf("%u %u\\n", low, high);
  }
}\n`, [ "-Wno-unused-parameter", "-I", syclDir ]);
    const fallback = stdout.trim().split("\n").map((l) => l.split(" ").map(Number));
    assert.equal(fallback.length, 256);
    for (let u = 0; u < 256; ++u) {
      const elems = [ u, (u + 1) & 255, (u + 85) & 255, (u + 170) & 255 ], word = packWord(elems);
      const low = prmt(word, u8Low, 0), high = prmt(word, u8High, 0);
      assert.deepEqual(fallback[u], [ low, high ]);
      elems.forEach((el, i) => assert.equal(((i < 2 ? low : high) >>> (16 * (i % 2))) & 0xffff, el));
    }
  });
});
