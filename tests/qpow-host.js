"use strict";

const {
  test, assert, path, spawnSync, buildCpp, native, plainDirectoryTest, plainTempDir, read, writeFiles,
} = require("./common/host-test");
const { cppWarnings, expectRun, extractCppBlock } = require("./common/cpp-source");

const host = "-DMOM_QPOW_HOST_TEST";
// Signed overflow traps (no sanitizer runtime needed) cover both nonce felts and field code.
const traps = [ "-fsanitize=signed-integer-overflow", "-fsanitize-undefined-trap-on-error" ];

// The reference vectors and the search-path identities are listed in tests/native/qpow-host.cpp.
test("QPoW host Poseidon2 matches the Quantus vectors, the search path the consensus hash, the device model its pins, " +
  "and the share nonces the native map", {
  skip: process.platform === "win32",
}, (t) => {
  const temporary = plainTempDir(t, "mom-qpow-host-");
  // The exact host reference, the host model of the NVPTX device path (lazy reduction), and the AMD field core, exact
  // and as on the device (lazy reduction).
  for (const { name, defines, pass } of [{ name: "qpow-host", defines: [ host ], pass: /^PASS qpow host reference$/m },
    { name: "qpow-model", defines: [ host, "-DMOM_QPOW_DEVICE_MODEL" ], pass: /^PASS qpow device model$/m },
    { name: "qpow-amd", defines: [ host, "-DMOM_QPOW_AMD_MODEL" ], pass: /^PASS qpow host reference$/m },
    { name: "qpow-amd-device", defines: [ host, "-DMOM_QPOW_AMD_MODEL", "-DMOM_QPOW_AMD_DEVICE_MODEL" ],
      pass: /^PASS qpow host reference$/m }]) {
    const executable = path.join(temporary, name);
    buildCpp(executable, [ ...traps, ...defines, native("qpow-host.cpp") ], { timeout: 0 });
    expectRun(executable, [], { timeout: 60000, stdout: pass });
  }
  // miner/submission.js maps a search counter to its share nonce apart from poseidon2.h's low_nonce, so the two must
  // agree: on the counters of tests/logic/qpow.js, whose copied constants stand in on Windows, and its submit vector.
  const { qpowSubmitParams } = require("../miner/submission");
  const logic = [ "000000000000003f", "000000007fffffff", "0000000080000000", "2000000000000000", "1fffffff80000001",
    "ffffffffffffffff" ].map((counter) => [ "00".repeat(32), counter ]);
  for (const [ high = "", counter = "" ] of [ ...logic, [ "2a".repeat(32), "1234567890abcdef" ]]) {
    const blob = "8d".repeat(32) + high;
    const print = expectRun(path.join(temporary, "qpow-host"), [ "print", blob, "0x" + counter ]);
    const params = qpowSubmitParams({ job_id: "j", blob: blob + "00".repeat(8) },
      { worker_id: "w", nonce: counter, hash: "81".repeat(32), mix_hash: "82".repeat(32) });
    assert.equal(params?.nonce, print.stdout.split(" ")[0], counter);
  }
});

// The production qpow() and search() on host work-groups (tests/native/qpow-segments.cpp), so the launch split at a
// 2^31 segment boundary and the steps upload between its launches run without a GPU.
test("QPoW mining calls across a segment boundary search each counter once, each launch with its segment's steps", {
  skip: process.platform === "win32",
}, (t) => {
  const temporary = plainTempDir(t, "mom-qpow-segments-");
  const qpow = read("sycl/qpow/qpow.cpp");
  const internal = read("sycl/lib-internal.h");
  writeFiles(temporary, {
    "sycl/sycl.hpp": "// Test-only: host-sycl.h defines the SYCL subset.\n",
    "qpow_search.inc": extractCppBlock(qpow, "static void search(State& s, const Segment& g,"),
    "qpow_entry.inc": extractCppBlock(qpow, "int qpow("),
    "round_up_size.inc": extractCppBlock(internal, "inline size_t mom_round_up_size("),
  });
  const executable = buildCpp(path.join(temporary, "qpow-segments"), [ "-pthread", ...traps, host, "-I", temporary,
    native("qpow-segments.cpp") ], { flags: [ "-std=c++20", "-O2", ...cppWarnings ], timeout: 0 });
  expectRun(executable, [], { timeout: 60000, stdout: /^PASS qpow segments$/m });
});

// The field-form gate of tests/native/qpow-field.cpp on the PTX of the NVPTX forms, at 6-bit words and without the
// counter run (DEVELOPMENT.md gives the full gate command). It needs a clang with the NVPTX target.
plainDirectoryTest("QPoW device field forms pass the field-form gate", "mom-qpow-field-", { skip: process.platform === "win32" }, (temporary, t) => {
  const ptx = path.join(temporary, "qpow-ptx.ptx"), gate = path.join(temporary, "qpow-field");
  const clang = [ process.env["CLANG"] || "", "clang", "clang-21" ].filter(Boolean).find((cc) =>
    /\bnvptx64\b/.test(spawnSync(cc, [ "--print-targets" ], { encoding: "utf8" }).stdout || ""));
  if (!clang) {
    t.skip("no clang with the NVPTX target (set CLANG)");
    return;
  }
  expectRun(clang, [ "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_80", "-nocudainc",
    "-nocudalib", "-O2", "-S", "-std=c++17", "-Wno-unknown-cuda-version", native("qpow-ptx.cu"),
    "-o", ptx ]);
  const source = native("qpow-field.cpp");
  buildCpp(gate + ".o", [ host, "-DMOM_QPOW_FIELD_EXACT", "-c", source ], { timeout: 0 });
  buildCpp(gate, [ host, "-pthread", "-DMOM_QPOW_DEVICE_MODEL", source, gate + ".o" ], { timeout: 0 });
  expectRun(gate, [ ptx, "6" ], { timeout: 120000, stdout: /^PASS qpow field gate$/m });
});
