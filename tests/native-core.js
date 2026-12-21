"use strict";

const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { AsyncWorker } = require("../runtime/core");
const { extractCppBlock } = require("./common/cpp-source");
const { tempDir } = require("./common/temp-dir");

test.describe("Native compute bridge adapter", { concurrency: false }, () => {
  /** @type {typeof globalThis.__momWorkerCreate | undefined} */
  let saved;
  /** @type {Array<[string, Array<[string, string]>]>} */
  let messages;
  const noop = () => undefined;
  test.beforeEach(() => {
    saved = globalThis.__momWorkerCreate;
    messages = [];
    globalThis.__momWorkerCreate = () => ({ post: (name, values) => { messages.push([ name, values ]); } });
  });
  test.afterEach(() => {
    if (saved) {
      globalThis.__momWorkerCreate = saved;
    } else {
      Reflect.deleteProperty(globalThis, "__momWorkerCreate");
    }
  });
  function worker() { return new AsyncWorker(noop, noop, noop); }
  test("constructor requires three callbacks", () => {
    assert.throws(() => Reflect.construct(AsyncWorker, [ noop, noop ]), /requires progress, complete, and error/);
  });
  test("constructor rejects non-function callbacks before creating native state", () => {
    let created = false; globalThis.__momWorkerCreate = () => { created = true; throw new Error("unexpected"); };
    assert.throws(() => Reflect.construct(AsyncWorker, [ noop, 1, noop ]), /callbacks must be functions/);
    assert.equal(created, false);
  });
  test("callbacks pass directly to native ownership without capturing the JS wrapper", () => {
    /** @type {unknown[]} */
    let callbacks = [];
    globalThis.__momWorkerCreate = (...args) => { callbacks = args; return { post: noop }; };
    worker(); assert.deepEqual(callbacks, [ noop, noop, noop ]);
  });
  test("message name is required and must be a string", () => {
    const instance = worker();
    assert.throws(() => Reflect.apply(instance.sendToCpp, instance, []), /requires a message name/);
    assert.throws(() => Reflect.apply(instance.sendToCpp, instance, [ 1 ]), /message name must be a string/);
    assert.deepEqual(messages, []);
  });
  test("omitted, undefined and null payloads produce empty message maps", () => {
    const instance = worker(); instance.sendToCpp("pause"); instance.sendToCpp("pause", undefined); instance.sendToCpp("pause", null);
    assert.deepEqual(messages, [[ "pause", []], [ "pause", []], [ "pause", []]]);
  });
  test("primitive and function payloads cannot reach native code", () => {
    const instance = worker();
    for (const value of [ 1, "bad", true, noop ]) {
      assert.throws(() => Reflect.apply(instance.sendToCpp, instance, [ "job", value ]), /values must be an object/);
    }
    assert.deepEqual(messages, []);
  });
  test("message fields preserve the Node addon's string coercion", () => {
    worker().sendToCpp("job", { height: 42, enabled: false, absent: undefined, empty: null, big: 1n << 80n });
    assert.deepEqual(messages[0]?.[1], [[ "height", "42" ], [ "enabled", "false" ], [ "absent", "undefined" ],
      [ "empty", "null" ], [ "big", (1n << 80n).toString() ]]);
  });
  test("enumerable inherited fields match the development message map", () => {
    const values = Object.assign(Object.create({ parent: "inherited" }), { own: "value" });
    worker().sendToCpp("job", values);
    assert.deepEqual(messages[0]?.[1], [[ "own", "value" ], [ "parent", "inherited" ]]);
  });
  test("symbol values fail before submitting a partial native message", () => {
    assert.throws(() => worker().sendToCpp("job", { valid: 1, bad: Symbol("bad") }), TypeError);
    assert.deepEqual(messages, []);
  });
  test("throwing property accessors cannot submit a partial message", () => {
    assert.throws(() => worker().sendToCpp("job", { get bad() { throw new Error("getter"); } }), /getter/);
    assert.deepEqual(messages, []);
  });
  test("native stopped/errors propagate without creating replacement workers", () => {
    let starts = 0;
    globalThis.__momWorkerCreate = () => {
      starts++;
      return { post() { throw new Error("AsyncWorker is stopped"); } };
    };
    assert.throws(() => worker().sendToCpp("job"), /is stopped/); assert.equal(starts, 1);
  });
  test("Unicode and embedded NUL field values are preserved", () => {
    worker().sendToCpp("job", { value: "é-💎\0tail" }); assert.equal(messages[0]?.[1][0]?.[1], "é-💎\0tail");
  });
});

test.describe("Native Core nonce batching and RandomX dataset slice regressions", {
  skip: process.platform !== "linux",
}, () => {
  const compiler = process.env["CXX"] || "c++";

  test("init_rx_dataset_thread guards small counts below 5 against AVX2 underflow", (t) => {
    const directory = tempDir(t, "mom-rx-slice-");
    const setup = fs.readFileSync(path.join(__dirname, "../native/job/setup.inc"), "utf8");
    const fn = extractCppBlock(setup, "static void init_rx_dataset_thread(");
    const file = path.join(directory, "rx-slice.cpp"), executable = path.join(directory, "rx-slice");
    fs.writeFileSync(file, [
      "#include <cassert>",
      "#include <utility>",
      "#include <vector>",
      "struct randomx_dataset {}; struct randomx_cache {};",
      "namespace xmrig { struct ICpuInfo { bool hasAVX2() const { return true; } };",
      "struct Cpu { static const ICpuInfo* info() { static ICpuInfo c; return &c; } }; }",
      "static std::vector<std::pair<unsigned long, unsigned long>> calls;",
      "static void randomx_init_dataset(randomx_dataset*, randomx_cache*, unsigned long s, unsigned long c) {",
      "  assert(c > 0);",
      "  calls.emplace_back(s, c);",
      "}",
      fn,
      "int main() {",
      "  randomx_dataset d; randomx_cache c;",
      "  init_rx_dataset_thread(&d, &c, 0, 0);",
      "  assert(calls.empty());",
      "  for (unsigned long count = 1; count < 5; ++count) {",
      "    calls.clear();",
      "    init_rx_dataset_thread(&d, &c, 0, count);",
      "    assert(calls.size() == 1 && calls[0].first == 0 && calls[0].second == count);",
      "  }",
      "  calls.clear();",
      "  init_rx_dataset_thread(&d, &c, 10, 7);",
      "  assert(calls.size() == 2);",
      "  assert(calls[0].first == 10 && calls[0].second == 5);",
      "  assert(calls[1].first == 12 && calls[1].second == 5);",
      "}", "",
    ].join("\n"));
    const build = spawnSync(compiler, [ "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", file, "-o", executable ],
      { encoding: "utf8", timeout: 30000 });
    assert.equal(build.status, 0, build.error?.message || build.stderr);
    const run = spawnSync(executable, [], { encoding: "utf8", timeout: 30000 });
    assert.equal(run.status, 0, run.error?.message || run.stderr);
  });

  test("prepare_lane_batch uses 64-bit stride arithmetic for large step widths", (t) => {
    const directory = tempDir(t, "mom-lane-batch-");
    const coreHeader = fs.readFileSync(path.join(__dirname, "../native/core.h"), "utf8");
    const nextBatch = extractCppBlock(coreHeader, "  inline UInt next_nonce_after_batch(");
    const laneBatch = extractCppBlock(coreHeader, "  template <typename UInt> UInt prepare_lane_batch(");
    const file = path.join(directory, "lane-batch.cpp"), executable = path.join(directory, "lane-batch");
    fs.writeFileSync(file, [
      "#include <cassert>",
      "#include <cstdint>",
      "#include <cstring>",
      `#include ${JSON.stringify(path.join(__dirname, "../native/job-boundary.h"))}`,
      "struct Worker {",
      "  uint8_t input[4 * 80]{};",
      "  unsigned m_batch = 4, m_input_len = 80, m_nonce_offset = 72, m_nonce_step = 0x40000001u;",
      "  uint64_t m_target = 1;",
      extractCppBlock(coreHeader, "  struct JobShape {") + " m_shape;",
      "  bool m_nonce_exhausted = false;",
      "  uint8_t* nonce_address(unsigned batch = 0) { return input + batch * m_input_len + m_nonce_offset; }",
      nextBatch,
      laneBatch,
      "};",
      "int main() {",
      "  Worker w;",
      "  const uint64_t next = w.prepare_lane_batch<uint64_t>(0x10ULL);",
      "  assert(!w.m_nonce_exhausted);",
      "  assert(mom::job_boundary::load_nonce<uint64_t>(w.nonce_address(3), true) == 0xc0000013ULL);",
      "  assert(next == 0x100000014ULL);",
      "}", "",
    ].join("\n"));
    const build = spawnSync(compiler, [ "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", file, "-o", executable ],
      { encoding: "utf8", timeout: 30000 });
    assert.equal(build.status, 0, build.error?.message || build.stderr);
    const run = spawnSync(executable, [], { encoding: "utf8", timeout: 30000 });
    assert.equal(run.status, 0, run.error?.message || run.stderr);
  });
});
