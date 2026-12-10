"use strict";
// GPU-free deferred-JIT regression for the shared NVIDIA Tensor Core helpers (sycl/nvidia-matrix.h)
// and their PearlHash and Octopus callers, using the actual sources rather than copied asm.
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const { spawnSync } = require("node:child_process"), test = require("node:test");
const { extractCppBlock } = require("./common/cpp-source");
const clang = "clang++-21", llc = "llc-21";
const ptxas = process.env["MOM_PEARL_PTXAS"] || "/usr/local/cuda-12.6/bin/ptxas";
const available = [ clang, llc ].every(command => spawnSync(command, [ "--version" ], { timeout: 5000 }).status === 0);
const assemblerAvailable = spawnSync(ptxas, [ "--version" ], { timeout: 5000 }).status === 0;
const source = (/** @type {string} */ file) => fs.readFileSync(path.join(__dirname, "..", file), "utf8");
/** @param {string} command @param {string[]} argv */
function run(command, argv) {
  const result = spawnSync(command, argv, { encoding: "utf8", timeout: 30000, maxBuffer: 4 * 1024 * 1024 });
  assert.ifError(result.error); assert.equal(result.signal, null); assert.equal(result.status, 0, result.stderr);
}

/** @param {string} name */
function scratchDirectory(name) {
  const retained = process.env["MOM_PEARL_LOWERING_OUTPUT"];
  const output = retained ? path.resolve(retained + "-" + name) : fs.mkdtempSync(path.join(os.tmpdir(), "nvidia-tensor-" + name + "-"));
  if (retained) { fs.mkdirSync(output, { mode: 0o700 }); }
  return { output, cleanup: () => { if (!retained) { fs.rmSync(output, { recursive: true, force: true }); } } };
}

const header = () => source("sycl/nvidia-matrix.h");
// Reflection mocks: every query is known unless `known` is cleared; the PTX version query follows it.
const reflectionMocks = `#include <cassert>
#define __acpp_if_target_sscp(...) __VA_ARGS__
static bool known = true;
static int version = 60, arch = 70, backend = 1, vendor = 1;
extern "C" bool __acpp_sscp_jit_reflect_knows_ptx_version() { return known; }
extern "C" int __acpp_sscp_jit_reflect_ptx_version() { assert(known); return version; }
namespace sycl::AdaptiveCpp_jit {
namespace compiler_backend { constexpr int ptx = 1; }
namespace vendor_id { constexpr int nvidia = 1; }
namespace reflection_query {
struct compiler_backend { static bool is_known() { return true; } static int get() { return backend; } };
struct target_vendor_id { static bool is_known() { return true; } static int get() { return vendor; } };
struct target_arch { static bool is_known() { return true; } static int get() { return arch; } };
}
template<class Q> bool knows() { return Q::is_known(); }
template<class Q> int reflect() { return Q::get(); }
}
`;
test.describe("NVIDIA Tensor Core deferred JIT lowering", () => {
  test("SM 7.x tensor sources keep bounded rank, shared staging, converged barriers and uniform selection", () => {
    const matrix = header(), tensor = source("sycl/pearlhash/tensor-search.inc");
    const dispatch = source("sycl/pearlhash/dispatch.inc"), octopus = source("sycl/octopus/matrix-search.inc");
    const target = extractCppBlock(matrix, "inline int ptx_target_sm(const int min_ptx)");
    for (const query of [ "compiler_backend", "target_vendor_id", "target_arch" ]) {
      assert.ok(target.includes(`jit::knows<query::${query}>() &&`));
    }
    assert.ok(target.includes("== jit::compiler_backend::ptx"));
    assert.ok(target.includes("== jit::vendor_id::nvidia"));
    assert.ok(target.includes("jit::knows<PtxVersion>() &&"));
    assert.ok(target.includes("jit::reflect<PtxVersion>() >= min_ptx"));
    assert.match(target, /return 0;/);
    assert.ok(extractCppBlock(matrix, "inline bool wmma_f16_target()").includes("has_f16_mma_8x8x4(ptx_target_sm(60))"));
    assert.ok(extractCppBlock(matrix, "inline bool wmma_s8_target()").includes("has_int8_mma(ptx_target_sm(63))"));
    const f16Load = extractCppBlock(matrix, "[[gnu::always_inline]] inline void wmma_load_f16(uint32_t fragment[8], const uint32_t* const tile)");
    assert.ok(f16Load.includes("if (wmma_f16_target())") && f16Load.includes("reflect<PtxVersion>() >= 63"));
    for (const variant of [ "a.sync.aligned.m16n16k16.row", "a.sync.m16n16k16.row", "b.sync.aligned.m16n16k16.col", "b.sync.m16n16k16.col" ]) {
      assert.ok(f16Load.includes(`wmma.load.${variant}.shared.f16`), variant);
    }
    const s8Load = extractCppBlock(matrix, "[[gnu::always_inline]] inline void wmma_load_s8(uint32_t fragment[2], const uint32_t* const tile)");
    assert.ok(s8Load.includes("if (wmma_s8_target())"));
    assert.ok(s8Load.includes("wmma.load.a.sync.aligned.m16n16k16.row.shared.s8"));
    assert.ok(s8Load.includes("wmma.load.b.sync.aligned.m16n16k16.col.shared.s8"));
    assert.match(matrix, /cvta\.to\.shared\.u64 p,%\[tile\]/);
    assert.match(matrix, /: \[tile\] "l"\(reinterpret_cast<uintptr_t>\(tile\)\)\s*\\\n\s*: "memory"\)/);
    assert.ok(extractCppBlock(matrix, "[[gnu::always_inline]] inline void wmma_mma_f16(uint32_t d[8], const uint32_t a[8],")
      .includes('wmma.mma.sync" SUFFIX ".m16n16k16.row.col.f32.f32'));
    const s8Mma = extractCppBlock(matrix, "[[gnu::always_inline]] inline void wmma_mma_s8(uint32_t d[8], const uint32_t a[2],");
    assert.ok(s8Mma.includes("if (wmma_s8_target())") && s8Mma.includes("wmma.mma.sync.aligned.m16n16k16.row.col.s32.s8.s8.s32"));
    assert.ok(extractCppBlock(matrix, "[[gnu::always_inline]] inline void s8x4_to_f16x2(const uint32_t word, uint32_t& low,")
      .includes("if (wmma_f16_target())"));
    // PearlHash: one uniform route per JIT target, int8 first, an exact DP4A otherwise.
    const supports = extractCppBlock(tensor, "static bool pearlhash_tensor_search_supports(const Buffers& b, const int m, const int n,");
    for (const term of [ "b.proof_rows == kSquareAxis", "b.proof_cols == kSquareAxis", "rank <= 1024",
      "rank % kPearlTensorDepth == 0", "k % rank == 0", "m % kPearlTensorBlock == 0", "n % kPearlTensorBlock == 0" ]) {
      assert.ok(supports.includes(term), term);
    }
    // One decision, made before compute_ab, selects both the packed layout and the register-direct search.
    assert.match(dispatch, /const bool tensor_search =\s+is_cuda && tuned_sycl && cuda_matrix && pearlhash_tensor_search_supports\(b, m, n, k, rank\);/);
    assert.match(dispatch, /const PearlTensorDirect tensor_direct =\s+tensor_search \? pearlhash_tensor_direct\(device, m, n, rank, cuda_dot_only\) : PearlTensorDirect::none;/);
    assert.match(dispatch, /if \(tensor_direct == PearlTensorDirect::turing\) compute_ab<false, true>\(q, b, seed, m, n, k, rank, \/\*portable=\*\/true\);\s+else if \(tensor_direct == PearlTensorDirect::volta\)\s+compute_ab<false, false, true>\(q, b, seed, m, n, k, rank, \/\*portable=\*\/true\);\s+else/);
    assert.equal(dispatch.split("compute_ab<false, true>(").length - 1, 2, "only the CUDA rank-128 JIT and the Turing direct search pack");
    assert.equal(dispatch.split("compute_ab<false, false, true>(").length - 1, 1, "only the Volta direct search lays out K16 slabs");
    assert.ok(dispatch.indexOf("const PearlTensorDirect tensor_direct") < dispatch.indexOf("if (tensor_direct == PearlTensorDirect::turing) compute_ab"));
    assert.match(dispatch, /if \(tensor_search\) \{\s+search_tensor\(q, b, seed, m, n, k, rank, dbg, cuda_dot_only, tensor_direct\);/);
    const kernel = extractCppBlock(tensor, "static void search_tensor_shape(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m,");
    const selector = extractCppBlock(tensor, "static void search_tensor(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m,");
    assert.match(selector, /if \(direct == PearlTensorDirect::turing\) return search_tensor_direct\(q, bb, seed, m, n, k, rank, dbg\);\s+if \(direct == PearlTensorDirect::volta\) return search_tensor_volta\(q, bb, seed, m, n, k, rank, dbg\);\s+if \(dot_only\)\s+return search_tensor_shape<2, 2, true>\(/);
    // The register-direct searches by architecture, Linux only, never the GTX 1660 DP4A: SM 7.5 on whole 128 x 256
    // groups, SM 7.0 on whole 128-square groups up to rank 256 (exact FP32 rank chunks).
    const directSupports = extractCppBlock(tensor, "static PearlTensorDirect pearlhash_tensor_direct(const sycl::device& device, const int m,");
    assert.ok(directSupports.includes("#if defined(__linux__)"));
    assert.ok(directSupports.includes("if (dot_only) return PearlTensorDirect::none;"));
    assert.ok(directSupports.includes("if (sm == 75 && m % 128 == 0 && n % 256 == 0) return PearlTensorDirect::turing;"));
    assert.ok(directSupports.includes("if (sm == 70 && m % 128 == 0 && n % 128 == 0 && rank <= 256) return PearlTensorDirect::volta;"));
    assert.ok(!directSupports.includes("get_info<sycl::info::device::name>"));
    const direct = extractCppBlock(tensor, "static void search_tensor_direct(sycl::queue& q, const Buffers& bb, const uint32_t seed, const int m,");
    assert.ok(!direct.includes("local_accessor") && !direct.includes("group_barrier"), "operands stay in registers");
    assert.ok(direct.includes("constexpr int group_rows = 128, group_cols = 256, group_size = 256, TC = 4;"));
    assert.ok(direct.includes("uint32_t acc[4][4][8] = {};"));
    assert.ok(direct.includes("const uint32_t fa[2] = {a[i].w[2 * half], a[i].w[2 * half + 1]};"));
    assert.ok(direct.includes("const uint32_t fb[2] = {b[j].w[half], b[j].w[2 + half]};"));
    assert.ok(direct.includes("mom::nvidia::wmma_mma_s8(acc[i][j], fa, fb);"));
    assert.ok(direct.includes("packet[i] = words[base + static_cast<size_t>(p) * 128 + i * 32];"));
    assert.ok(direct.includes("const int next = p + 2 < packets ? p + 2 : p + 1;"), "the last prefetch stays inside the slab");
    // The fold exchange is a mask blend: a select between folded[] elements kept the array in local memory.
    assert.ok(direct.includes("keep = low ^ ((low ^ high) & upper);") && !direct.includes("upper ? folded[count / 2 + i] : folded[i]"));
    assert.ok(direct.includes("checksum.fetch_add(tile_mix(tile_row, tile_col, words));"));
    // Turing selects its 128-square group by architecture, not by board name.
    assert.match(selector, /constexpr int wide = 2 \* kPearlTensorBlock;\s+const int sm = mom::nvidia::compute_capability\(q\.get_device\(\)\);\s+if \(sm == 75 && m % wide == 0 && n % wide == 0\)\s+return search_tensor_shape<4, 2, false, true, wide>\(q, bb, seed, m, n, k, rank, dbg\);/);
    // Pascal DP4A selects its register-blocked 128-square group by architecture as well.
    assert.match(selector, /if \(sm == 61 && m % wide == 0 && n % wide == 0\)\s+return search_tensor_shape<4, 4, false, false, wide>\(q, bb, seed, m, n, k, rank, dbg\);/);
    assert.match(selector, /if \(sm == 70 && m % wide == 0 && n % wide == 0\)\s+return search_tensor_shape<2, 4, false, false, wide>\(q, bb, seed, m, n, k, rank, dbg\);/);
    assert.ok(!selector.includes("get_info<sycl::info::device::name>"));
    assert.ok(selector.includes("search_tensor_shape<2, 2>(q, bb, seed, m, n, k, rank, dbg);"));
    assert.ok(kernel.includes("const bool s8 = !DotOnly && mom::nvidia::wmma_s8_target();"));
    assert.ok(kernel.includes("const bool f16 = !DotOnly && !s8 && !CompactInt8 && mom::nvidia::wmma_f16_target();"));
    assert.ok(kernel.includes("mom::nvidia::wmma_grid<TR, TC>(s8, partial, a_ref, b_ref);"));
    assert.ok(kernel.includes("mom::nvidia::dot4_s8<true>("));
    assert.equal(kernel.split("sycl::group_barrier(it.get_group());").length - 1, 2);
    assert.ok(kernel.includes("constexpr int shared_words = CompactInt8 ? panel_words : 2 * panel_words;"));
    assert.ok(kernel.includes("sycl::local_accessor<uint32_t, 1> shared(sycl::range<1>(shared_words + 8), h);"));
    assert.ok(kernel.includes("(reinterpret_cast<uintptr_t>(base) + 31) & ~static_cast<uintptr_t>(31)"));
    assert.ok(!tensor.includes("__builtin_trap") && !matrix.includes("__builtin_trap"));
    // Octopus: work-group barriers around every staged stage, the same uniform selection.
    const gemm = extractCppBlock(octopus, "static sycl::event native_gemm_wmma(sycl::queue& queue, const int8_t* const a,");
    assert.ok(gemm.includes("const bool s8 = mom::nvidia::wmma_s8_target();"));
    assert.ok(gemm.includes("mom::nvidia::s8x4_to_f16x2(") && gemm.includes("mom::nvidia::wmma_grid<warp_tiles, warp_tiles>("));
    assert.ok(gemm.includes("mom::nvidia::wmma_store_m16n16k16_f32("));
    assert.equal(gemm.split("sycl::group_barrier(item.get_group());").length - 1, 2);
  });
  test("Actual reflection predicates fail closed and split SM70+ PTX60+ from SM75+ PTX63+", {
    skip: available ? false : "LLVM21 clang/llc unavailable",
  }, () => {
    const matrix = header();
    const blocks = [ "struct PtxVersion", "inline int ptx_target_sm(const int min_ptx)",
      "inline bool wmma_f16_target()",
      "inline bool wmma_s8_target()" ].map(anchor => extractCppBlock(matrix, anchor));
    const { output, cleanup } = scratchDirectory("reflection");
    try {
      const cpp = path.join(output, "actual-predicate.cpp"), exe = path.join(output, "actual-predicate");
      fs.writeFileSync(cpp, reflectionMocks + `namespace mom::nvidia {
constexpr bool has_f16_mma_8x8x4(int sm) { return sm >= 70; }
constexpr bool has_int8_mma(int sm) { return sm >= 75; }
${blocks[0]};
${blocks.slice(1).join("\n")}
}
int main() {
  using namespace mom::nvidia;
  for(int sm = 69; sm <= 80; ++sm) for(int ptx = 59; ptx <= 66; ++ptx) {
    arch = sm; version = ptx;
    const bool s8 = wmma_s8_target(), f16 = !s8 && wmma_f16_target();
    assert(s8 == (sm >= 75 && ptx >= 63));
    assert(f16 == (sm >= 70 && ptx >= 60 && !s8));
  }
  arch = 75; version = 63; known = false; assert(!wmma_f16_target() && !wmma_s8_target());
  known = true; backend = 0; assert(!wmma_f16_target() && !wmma_s8_target());
  backend = 1; vendor = 0; assert(!wmma_f16_target() && !wmma_s8_target());
}
`);
      run(clang, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", cpp, "-o", exe ]);
      run(exe, []);
    } finally { cleanup(); }
  });
  test("Actual block swizzle covers every block once and cache admission rejects malformed overrides", {
    skip: available ? false : "LLVM21 clang/llc unavailable",
  }, () => {
    const tensor = source("sycl/pearlhash/tensor-search.inc"), internal = source("sycl/lib-internal.h");
    const lines = (/** @type {RegExp} */ pattern) => (pattern.exec(tensor) ?? assert.fail(String(pattern)))[0];
    const swizzle = [ /const uint32_t g = static_cast<uint32_t>\(it\.get_group\(0\)\), area = super \* super;/,
      /const uint32_t block_row = [^;]+;/, /const uint32_t block_col = [^;]+;/ ].map(lines).join("\n");
    const admission = [ /uint32_t super = static_cast<uint32_t>\(pearlhash_cuda_legacy_cache_block\(\) \/ side\);/,
      /if \(super < 2 \|\| blocks_h % super != 0 \|\| blocks_w % super != 0\)\s+super = 1;/,
      /const uint32_t supers_w = blocks_w \/ super;/ ].map(lines).join("\n");
    const cache = extractCppBlock(tensor, "static int pearlhash_cuda_legacy_cache_block()");
    const parser = extractCppBlock(internal, "inline bool mom_parse_env_ulong(const char* const name, unsigned long& out)");
    const { output, cleanup } = scratchDirectory("contract");
    try {
      const cpp = path.join(output, "actual-contract.cpp"), exe = path.join(output, "actual-contract");
      fs.writeFileSync(cpp, `#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <vector>
${parser}
${cache}
static void set(const char* value) {
#ifdef _WIN32
  _putenv_s("MOM_PEARLHASH_CU_BLK", value ? value : "");
#else
  if(value) setenv("MOM_PEARLHASH_CU_BLK", value, 1); else unsetenv("MOM_PEARLHASH_CU_BLK");
#endif
}
struct Item { uint32_t group; uint32_t get_group(int) const { return group; } };
static void cover(uint32_t blocks_h, uint32_t blocks_w, const int side) {
${admission}
  std::vector<int> seen(static_cast<size_t>(blocks_h) * blocks_w);
  for (uint32_t group = 0; group < blocks_h * blocks_w; ++group) {
    const Item it{group};
${swizzle}
    assert(block_row < blocks_h && block_col < blocks_w);
    ++seen[static_cast<size_t>(block_row) * blocks_w + block_col];
  }
  for (int count : seen) assert(count == 1);
}
int main() {
  set(nullptr);
#if defined(__linux__)
  assert(pearlhash_cuda_legacy_cache_block() == 16);
#else
  assert(pearlhash_cuda_legacy_cache_block() == 0);
#endif
  for(const char* value : {"", "-1", "+1", " 64", "64x", "2147483648", "999999999999999999999999999"}) {
    set(value); assert(pearlhash_cuda_legacy_cache_block() == 0);
  }
  set("0"); assert(pearlhash_cuda_legacy_cache_block() == 0);
  set("64"); assert(pearlhash_cuda_legacy_cache_block() == 64);
  for (const char* value : {"16", "8", "4", "0", "12", "64"}) {
    set(value);
    for (int side : {4, 8})
      for (uint32_t h : {1u, 4u, 8u, 12u, 32u}) for (uint32_t w : {1u, 4u, 6u, 16u, 32u}) cover(h, w, side);
  }
}
`);
      run(clang, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", cpp, "-o", exe ]);
      run(exe, []);
    } finally { cleanup(); }
  });
  test("Actual packed K32 offsets feed the register-direct WMMA fragments the exact Turing product", {
    skip: available ? false : "LLVM21 clang/llc unavailable",
  }, () => {
    const offset = extractCppBlock(source("sycl/pearlhash/matrix.inc"),
      "template <bool IsA> static inline size_t nvidia_vector128_offset(size_t row, size_t depth, int k)");
    const { output, cleanup } = scratchDirectory("direct-fragments");
    try {
      const cpp = path.join(output, "direct-fragments.cpp"), exe = path.join(output, "direct-fragments");
      // IMMA.8816 thread t holds A row t / 4 and B column t / 4 at depths 4 * (t % 4) .. + 3, and accumulates
      // D[t / 4][2 * (t % 4) + e]. The m16n16k16 WMMA passes fragment registers 0/1 of A (rows 0-7, 8-15) and of B
      // (columns 0-7, 8-15) to its four IMMA.8816. Replay search_tensor_direct's word choice over two packets of one
      // 64-row A slab and one 64-column B slab against the plain product.
      fs.writeFileSync(cpp, `#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>
${offset}
int main() {
  constexpr int k = 64, packets = k / 32;
  std::vector<int8_t> a(64 * k), b(64 * k), pa(64 * k), pb(64 * k);
  for (size_t i = 0; i < a.size(); ++i) { a[i] = int8_t(std::rand() % 255 - 127); b[i] = int8_t(std::rand() % 255 - 127); }
  for (size_t row = 0; row < 64; ++row)
    for (size_t depth = 0; depth < k; ++depth) {
      pa[nvidia_vector128_offset<true>(row, depth, k)] = a[row * k + depth];
      pb[nvidia_vector128_offset<false>(row, depth, k)] = b[row * k + depth];
    }
  // packet[g].w[w] of lane t: the kernel reads 16-byte word (slab * packets + p) * 128 + g * 32 + t.
  const auto byte = [&](const std::vector<int8_t>& m, int p, int g, int t, int w, int x) {
    return int(m[((size_t(p) * 128 + g * 32 + t) * 16) + w * 4 + x]);
  };
  long c[64][64] = {};
  for (int p = 0; p < packets; ++p)
    for (int half = 0; half < 2; ++half)
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          for (int fa = 0; fa < 2; ++fa)
            for (int fb = 0; fb < 2; ++fb)
              for (int t = 0; t < 32; ++t)
                for (int e = 0; e < 2; ++e) {
                  const int row = t / 4, col = 2 * (t % 4) + e;
                  long sum = 0;
                  for (int q = 0; q < 4; ++q)
                    for (int x = 0; x < 4; ++x)
                      sum += byte(pa, p, i, 4 * row + q, 2 * half + fa, x) * byte(pb, p, j, 4 * col + q, fb ? 2 + half : half, x);
                  c[16 * i + 8 * fa + row][16 * j + 8 * fb + col] += sum;
                }
  for (int r = 0; r < 64; ++r)
    for (int col = 0; col < 64; ++col) {
      long expected = 0;
      for (int d = 0; d < k; ++d) expected += long(a[r * k + d]) * b[col * k + d];
      assert(c[r][col] == expected);
    }
}
`);
      run(clang, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", cpp, "-o", exe ]);
      run(exe, []);
    } finally { cleanup(); }
  });
  test("Actual fragment, grid and conversion helpers lower through SSCP at their PTX floors", {
    skip: available ? false : "LLVM21 clang/llc unavailable",
  }, () => {
    const matrix = header();
    const begin = matrix.indexOf("#define MOM_NVIDIA_WMMA_LOAD"), end = matrix.indexOf("#undef MOM_NVIDIA_WMMA_ACCUMULATOR");
    assert.ok(begin > 0 && end > begin);
    const fragments = matrix.slice(begin, end + "#undef MOM_NVIDIA_WMMA_ACCUMULATOR".length);
    const grid = extractCppBlock(matrix, "[[gnu::always_inline]] inline void wmma_grid(const bool s8, uint32_t (&d)[R][C][8],");
    const convert = extractCppBlock(matrix, "[[gnu::always_inline]] inline void s8x4_to_f16x2(const uint32_t word, uint32_t& low,");
    assert.ok(grid.startsWith("template <int R, int C>"));
    const { output, cleanup } = scratchDirectory("lowering");
    try {
      /** @param {string} name @param {boolean} s8 @param {number} version @param {string} sm */
      const lower = (name, s8, version, sm) => {
        const cpp = path.join(output, name + ".cpp"), ir = path.join(output, name + ".ll"), ptx = path.join(output, name + ".ptx");
        fs.writeFileSync(cpp, `#include <cstdint>
#define __acpp_if_target_sscp(...) __VA_ARGS__
namespace sycl {
template <class T, class U> T bit_cast(U x) { return __builtin_bit_cast(T, x); }
struct half { uint16_t bits; explicit half(int value) : bits(static_cast<uint16_t>(value)) {} };
namespace AdaptiveCpp_jit { template <class Q> constexpr int reflect() { return ${version}; } }
}
namespace mom::nvidia {
struct PtxVersion {};
constexpr bool wmma_f16_target() { return true; }
constexpr bool wmma_s8_target() { return ${s8}; }
${fragments}
${grid}
${convert}
}
extern "C" void probe(uint32_t *d, const uint32_t *a0, const uint32_t *a1, const uint32_t *b0, const uint32_t *b1,
                      uint32_t word, uint32_t *halves) {
  uint32_t acc[2][2][8];
  for (int i = 0; i < 32; ++i) acc[i / 16][i / 8 % 2][i % 8] = d[i];
  const uint32_t* const a[2] = {a0, a1};
  const uint32_t* const b[2] = {b0, b1};
  mom::nvidia::wmma_grid<2, 2>(${s8}, acc, a, b);
  for (int i = 0; i < 32; ++i) d[i] = acc[i / 16][i / 8 % 2][i % 8];
  mom::nvidia::s8x4_to_f16x2(word, halves[0], halves[1]);
}
`);
        run(clang, [ "-std=c++17", "-O3", "-S", "-emit-llvm", cpp, "-o", ir ]);
        fs.appendFileSync(ir, '\n!nvvm.annotations = !{!900}\n!900 = !{ptr @probe, !"kernel", i32 1}\n');
        run(llc, [ "--mtriple=nvptx64-nvidia-cuda", "--march=nvptx64", "--frame-pointer=none",
          "--mattr=+ptx" + version, "--mcpu=" + sm, "-O3", "-o", ptx, ir ]);
        const emitted = fs.readFileSync(ptx, "utf8");
        assert.ok(emitted.includes(".target " + sm) && emitted.includes(".version " + (version / 10).toFixed(1)));
        assert.ok(!emitted.includes(".local"), "fragments must stay in registers");
        if (assemblerAvailable) {
          const result = spawnSync(ptxas, [ "-arch=" + sm, ptx, "-o", path.join(output, name + ".cubin") ],
            { encoding: "utf8", timeout: 30000, maxBuffer: 4 * 1024 * 1024 });
          assert.ifError(result.error); assert.equal(result.signal, null); assert.equal(result.status, 0, result.stderr);
        }
        return emitted;
      };
      for (const version of [ 60, 63, 64 ]) {
        const aligned = version >= 63 ? ".aligned" : "";
        const emitted = lower("f16-" + version, false, version, "sm_70");
        assert.equal(emitted.split(`wmma.load.a.sync${aligned}.m16n16k16.row.shared.f16`).length - 1, 2);
        assert.equal(emitted.split(`wmma.load.b.sync${aligned}.m16n16k16.col.shared.f16`).length - 1, 2);
        assert.equal(emitted.split(`wmma.mma.sync${aligned}.m16n16k16.row.col.f32.f32`).length - 1, 4);
        assert.ok(emitted.includes("cvta.to.shared.u64"));
        assert.match(emitted, /sub\.rn\.f16x2 %r\d+, l, bias;/);
        assert.match(emitted, /sub\.rn\.f16x2 %r\d+, h, bias;/);
        assert.ok(!emitted.includes(".s8"));
      }
      const emitted = lower("s8", true, 63, "sm_75");
      assert.equal(emitted.split("wmma.load.a.sync.aligned.m16n16k16.row.shared.s8").length - 1, 2);
      assert.equal(emitted.split("wmma.load.b.sync.aligned.m16n16k16.col.shared.s8").length - 1, 2);
      assert.equal(emitted.split("wmma.mma.sync.aligned.m16n16k16.row.col.s32.s8.s8.s32").length - 1, 4);
      assert.ok(!emitted.includes(".f16 "));
      if (!assemblerAvailable) { console.log("CUDA12.6 ptxas unavailable: LLVM-only result, not assembler qualification"); }
    } finally { cleanup(); }
  });
  test("The actual SM61 signed-dot path lowers to DP4A without Tensor Core instructions", {
    skip: available ? false : "LLVM21 clang/llc unavailable",
  }, () => {
    const feature = source("sycl/nvidia-features.h"), dot = source("sycl/nvidia-dot.h");
    const dp4a = extractCppBlock(feature, "constexpr bool has_dp4a(");
    const helper = [ "inline uint32_t dot4(", "template <bool Native> inline uint32_t dot4_s8(" ]
      .map(anchor => extractCppBlock(dot, anchor)).join("\n");
    const { output, cleanup } = scratchDirectory("pascal-dot");
    try {
      const cpp = path.join(output, "pascal-dot.cpp"), ir = path.join(output, "pascal-dot.ll");
      const ptx = path.join(output, "pascal-dot.ptx");
      fs.writeFileSync(cpp, reflectionMocks + `#include <cstdint>
#define MOM_SYCL_ADAPTIVECPP_CUDA
namespace mom::nvidia {
${dp4a}
${helper}
}
extern "C" void probe(uint32_t* out, uint32_t a, uint32_t b, uint32_t accumulator) {
  arch = 61;
  *out = mom::nvidia::dot4_s8<true>(a, b, accumulator);
}
`);
      run(clang, [ "-std=c++17", "-O3", "-S", "-emit-llvm", cpp, "-o", ir ]);
      fs.appendFileSync(ir, '\n!nvvm.annotations = !{!900}\n!900 = !{ptr @probe, !"kernel", i32 1}\n');
      run(llc, [ "--mtriple=nvptx64-nvidia-cuda", "--march=nvptx64", "--frame-pointer=none",
        "--mattr=+ptx75", "--mcpu=sm_61", "-O3", "-o", ptx, ir ]);
      const emitted = fs.readFileSync(ptx, "utf8");
      assert.ok(emitted.includes(".target sm_61"));
      assert.equal(emitted.split("dp4a.s32.s32").length - 1, 1, "SM61 must select the production signed DP4A helper");
      assert.ok(!/\b(?:wmma|mma)\./.test(emitted), "SM61 output must not contain Tensor Core instructions");
      assert.ok(!emitted.includes("mul.lo.s32"), "the known SM61 target must not fall back to scalar byte products");
      if (assemblerAvailable) { run(ptxas, [ "-arch=sm_61", ptx, "-o", path.join(output, "pascal-dot.cubin") ]); }
    } finally { cleanup(); }
  });
  test("Actual Volta K16 slabs feed the register-direct FP16 WMMA fragments the exact product", {
    skip: available ? false : "LLVM21 clang/llc unavailable",
  }, () => {
    const matrix = source("sycl/pearlhash/matrix.inc"), tensor = source("sycl/pearlhash/tensor-search.inc");
    const offset = extractCppBlock(matrix, "static inline size_t volta_k16_offset(size_t row, size_t depth, int k)");
    const kernel = extractCppBlock(tensor, "static void search_tensor_volta(sycl::queue& q, const Buffers& bb, const uint32_t seed,");
    const lines = (/** @type {RegExp} */ pattern) => (pattern.exec(kernel) ?? assert.fail(String(pattern)))[0];
    const bias = (/constexpr int kVoltaK16Bias = [^;]+;/.exec(matrix) ?? assert.fail("bias"))[0];
    const start = lines(/constexpr uint32_t start = [^;]+;/);
    // The lane's fragment addressing, exactly as the kernel computes it.
    const fragment = [ /const int warp_row = [^;]+;/, /const int octet = [^;]+;/, /const size_t a_row = [^;]+;/,
      /const size_t b_col = [^;]+;/, /const size_t a_word = [^;]+;/, /const size_t b_word = [^;]+;/ ].map(lines).join("\n");
    // One word per fragment: step s, tile i at 16 i words.
    assert.ok(kernel.includes("raw_a[i] = words_a[a_word + static_cast<size_t>(s) * 64 + i * 16];"));
    assert.ok(kernel.includes("raw_b[j] = words_b[b_word + static_cast<size_t>(s) * 64 + j * 16];"));
    assert.ok(kernel.includes("mom::nvidia::s8x4_to_f16x2(word.w[w] ^ 0x80808080u, fragment[2 * w], fragment[2 * w + 1]);"));
    assert.ok(kernel.includes("mom::nvidia::wmma_mma_f16(acc[i][j], fa[i], fb[j]);"));
    assert.ok(kernel.includes("cell[e] += bits - start;") && kernel.includes("bits = start;"));
    assert.ok(!kernel.includes("local_accessor") && !kernel.includes("group_barrier"), "operands stay in registers");
    const { output, cleanup } = scratchDirectory("volta-fragments");
    try {
      const cpp = path.join(output, "volta-fragments.cpp"), exe = path.join(output, "volta-fragments");
      // sm_70 m16n16k16 FP16 WMMA (read off ptxas 12.6 SASS of wmma.load): lane l with octet o = l / 4 % 4 and
      // q = l / 16 * 4 + l % 4 holds A row (o & 1) * 8 + q and B column (o >> 1) * 8 + q, depths 0-15 two per
      // register. Rebuild each 16 x 16 tile from the fragments the kernel loads, require duplicated rows and columns
      // to agree, and compare the product with the plain one for two 128-square groups.
      fs.writeFileSync(cpp, `#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
${bias}
${start}
${offset}
template <int TR, int TC> static void check() {
  constexpr int Block = 128, side = Block / 16, warp_cols = side / TC;
  constexpr int m = 256, n = 128, k = 64, steps = k / 16;
  std::vector<int8_t> a(size_t(m) * k), b(size_t(n) * k), pa(a.size()), pb(b.size());
  for (auto& v : a) v = int8_t(std::rand() % 255 - 127);
  for (auto& v : b) v = int8_t(std::rand() % 255 - 127);
  for (size_t row = 0; row < m; ++row)
    for (size_t depth = 0; depth < k; ++depth) pa[volta_k16_offset(row, depth, k)] = int8_t(a[row * k + depth] ^ kVoltaK16Bias);
  for (size_t col = 0; col < n; ++col)
    for (size_t depth = 0; depth < k; ++depth) pb[volta_k16_offset(col, depth, k)] = int8_t(b[col * k + depth] ^ kVoltaK16Bias);
  // The converted element: s8x4_to_f16x2 of the word XOR 0x80808080, i.e. the signed byte (exactness tested below).
  const auto element = [](const std::vector<int8_t>& packed, size_t word, int depth) {
    return int(int8_t(uint8_t(packed[word * 16 + depth]) ^ 0x80));
  };
  for (uint32_t block_row = 0; block_row < m / Block; ++block_row)
    for (int warp = 0; warp < side * side / (TR * TC); ++warp)
      for (int i = 0; i < TR; ++i)
        for (int j = 0; j < TC; ++j) {
          const uint32_t block_col = 0;
          const size_t row_base = size_t(block_row) * Block, col_base = size_t(block_col) * Block;
          int tile_a[16][16], tile_b[16][16];
          bool seen_a[16] = {}, seen_b[16] = {};
          long d[16][16] = {};
          for (int s = 0; s < steps; ++s) {
            std::memset(seen_a, 0, sizeof(seen_a));
            std::memset(seen_b, 0, sizeof(seen_b));
            for (int lane = 0; lane < 32; ++lane) {
${fragment}
              const int ra = (octet & 1) * 8 + quad, cb = (octet >> 1) * 8 + quad;
              for (int x = 0; x < 16; ++x) {
                const int va = element(pa, a_word + size_t(s) * 64 + i * 16, x);
                const int vb = element(pb, b_word + size_t(s) * 64 + j * 16, x);
                if (seen_a[ra]) assert(tile_a[ra][x] == va);
                if (seen_b[cb]) assert(tile_b[cb][x] == vb);
                tile_a[ra][x] = va, tile_b[cb][x] = vb;
              }
              seen_a[ra] = seen_b[cb] = true;
              (void)warp_col;
            }
            for (int r = 0; r < 16; ++r) assert(seen_a[r] && seen_b[r]);
            for (int r = 0; r < 16; ++r)
              for (int c = 0; c < 16; ++c)
                for (int x = 0; x < 16; ++x) d[r][c] += long(tile_a[r][x]) * tile_b[c][x];
          }
          const int warp_row = warp / warp_cols * TR, warp_col = warp % warp_cols * TC;
          for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) {
              const size_t row = row_base + size_t(warp_row + i) * 16 + r, col = col_base + size_t(warp_col + j) * 16 + c;
              long expected = 0;
              for (int x = 0; x < k; ++x) expected += long(a[row * k + x]) * b[col * k + x];
              assert(d[r][c] == expected);
            }
        }
}
int main() {
  check<4, 2>();
  // A rank-256 chunk stays below 2^22, so FP32 from 1.5 * 2^23 holds it exactly and the bit difference is the sum.
  assert(256L * 127 * 127 < (1L << 22));
  for (long p = -(1L << 22) + 1; p < (1L << 22); p += 997) {
    const float sum = 12582912.0f + float(p);
    uint32_t bits;
    std::memcpy(&bits, &sum, sizeof(bits));
    assert(int32_t(bits - start) == p);
  }
}
`);
      run(clang, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", cpp, "-o", exe ]);
      run(exe, []);
    } finally { cleanup(); }
  });
  test("The int8 to FP16 byte-permute conversion is exact for every byte", () => {
    // Model prmt.b32 (default mode) and sub.rn.f16x2 on the actual selector and bias constants.
    const matrix = header(), convert = extractCppBlock(matrix, "[[gnu::always_inline]] inline void s8x4_to_f16x2(const uint32_t word, uint32_t& low,");
    const constant = (/** @type {RegExp} */ pattern) => Number((pattern.exec(convert) ?? assert.fail(String(pattern)))[1]);
    const bias = constant(/mov\.b32 bias, (0x[0-9a-f]+);/), lowSelector = constant(/prmt\.b32 l, %2, 0x64646464, (0x[0-9a-f]+);/);
    const highSelector = constant(/prmt\.b32 h, %2, 0x64646464, (0x[0-9a-f]+);/), filler = 0x64646464;
    const prmt = (/** @type {number} */ a, /** @type {number} */ selector) => {
      let result = 0;
      for (let byte = 0; byte < 4; ++byte) {
        const index = (selector >>> (4 * byte)) & 7;
        result |= (((index < 4 ? a >>> (8 * index) : filler >>> (8 * (index - 4))) & 255) << (8 * byte));
      }
      return result >>> 0;
    };
    const half = (/** @type {number} */ bits) => {
      const exponent = (bits >> 10) & 31, mantissa = bits & 1023, sign = bits & 0x8000 ? -1 : 1;
      assert.ok(exponent > 0 && exponent < 31);
      return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
    };
    // Distinct bytes check the element order too: word byte i must land in half i of (low, high).
    const signed = (/** @type {number} */ value) => ((value + 128) & 255) - 128;
    for (let x = -128; x < 128; ++x) {
      const elements = [ x, signed(x + 1), signed(x + 85), signed(x + 170) ];
      const word = (elements.reduce((packed, value, index) => packed | ((value & 255) << (8 * index)), 0) ^ 0x80808080) >>> 0;
      // Element i is half i % 2 of the low word (i < 2) or the high word.
      elements.forEach((element, index) => {
        const selector = index < 2 ? lowSelector : highSelector, shift = 16 * (index % 2);
        const value = half((prmt(word, selector) >>> shift) & 0xffff) - half((bias >>> shift) & 0xffff);
        assert.equal(value, element);  // exact: FP16 represents every integer up to 2048
      });
    }
  });
});
