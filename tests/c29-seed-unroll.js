"use strict";

const { test, assert, fs, path, spawnOk } = require("./common/host-test");

const seedPath = process.env["MOM_C29_SEED_SOURCE"] || path.join(__dirname, "../sycl/c29/seed.inc");
const seed = fs.readFileSync(seedPath, "utf8");
const loop = "for (uint32_t hash_index = 0; hash_index < EDGE_BLOCK_SIZE; hash_index++) {";
const guard = "#if defined(_WIN32) && defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)";
const pragma = "#pragma clang loop unroll_count(2)";

function seedUnrollDirectives() {
  const lines = seed.split(/\r?\n/).map(line => line.trim());
  const loopLines = lines.flatMap((line, index) => line === loop ? [ index ] : []);
  assert.equal(loopLines.length, 1, "Expected exactly one C29 seed hash_index loop");

  const before = lines.slice(0, loopLines[0]);
  function previous(skip) {
    while (before.length && skip(before.at(-1))) { before.pop(); }
    return before.pop();
  }
  const comment = line => line.startsWith("//");
  assert.equal(previous(line => !line), "#endif", "The pragma guard must end immediately before the seed loop");
  const actualPragma = previous(comment), actualGuard = previous(comment);
  assert.equal(actualPragma, pragma, "The seed loop must use unroll_count(2)");
  assert.equal(actualGuard, guard, "The seed unroll pragma must be Windows AdaptiveCPP HIP-only");
  const meaningful = lines.slice(before.length, loopLines[0]).filter(line => line && !comment(line));
  assert.deepEqual(meaningful, [ guard, pragma, "#endif" ]);
  return { guard: actualGuard, pragma: actualPragma };
}

test.describe("C29 seed unroll guard", { concurrency: false }, () => {
  test("keeps the exact HIP-specific unroll pragma adjacent to the seed loop", () => { seedUnrollDirectives(); });

  test("preprocesses only for Windows AdaptiveCPP HIP",
    { skip: process.platform === "win32" ? "c++ preprocessing fixture is Linux-only" : false }, () => {
      const { guard: actualGuard, pragma: actualPragma } = seedUnrollDirectives();
      const marker = "int mom_c29_seed_unroll_active;";
      const fixture = `${actualGuard}\n${actualPragma}\n${marker}\n#endif\n`;
      const cases = [
        { name: "Windows AdaptiveCPP HIP", defines: [ "_WIN32", "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_HAS_HIP" ], active: true },
        { name: "Linux AdaptiveCPP HIP", defines: [ "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_HAS_HIP" ], active: false },
        { name: "Windows HIP without AdaptiveCPP", defines: [ "_WIN32", "MOM_SYCL_HAS_HIP" ], active: false },
        { name: "Windows CUDA", defines: [ "_WIN32", "MOM_SYCL_ADAPTIVECPP", "MOM_SYCL_HAS_CUDA" ], active: false },
        { name: "Windows oneAPI", defines: [ "_WIN32", "MOM_SYCL_HAS_ONEAPI" ], active: false },
      ];

      for (const item of cases) {
        const result = spawnOk("c++", [
          ...item.defines.map(name => `-D${name}=1`), "-E", "-P", "-x", "c++", "-",
        ], { input: fixture, encoding: "utf8", timeout: 10000 }, item.name + " preprocessing failed");
        assert.equal(result.stdout.includes(actualPragma), item.active, `${item.name} pragma result`);
        assert.equal(result.stdout.includes(marker), item.active, `${item.name} guard result`);
      }
    });
});
