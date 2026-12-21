"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const nodeNet = require("node:net");
const { Socket, connect, isIP } = require("../runtime/net");
const bytes = require("../runtime/bytes");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const esbuild = require("esbuild");
const { extractCppBlock } = require("./common/cpp-source");
const { tempDir } = require("./common/temp-dir");

test.describe("Native TCP adapter", { concurrency: false }, () => {
  /** @type {(event: string, value?: unknown) => void} */
  let dispatch;
  /** @type {Array<{id: number, data: Buffer}>} */
  let writes;
  /** @type {Array<number | boolean>} */
  let actions;
  /** @type {number | null | undefined} */
  let connectTimeout;
  /** @type {number} */
  let connectCalls;
  /** @type {Record<string, unknown>} */
  const saved = {};
  const names = [ "__momTCPConnect", "__momTCPWrite", "__momHandleClose", "__momHandleRef", "__momTCPEnd",
    "__momIsIP" ];

  test.beforeEach(() => {
    for (const name of names) { saved[name] = Reflect.get(globalThis, name); }
    writes = []; actions = []; connectTimeout = undefined; connectCalls = 0;
    globalThis.__momTCPConnect = function(host, port, callback) {
      assert.equal(host, "127.0.0.1"); assert.equal(port, 1234); dispatch = callback;
      connectTimeout = /** @type {number | null | undefined} */ (arguments[3]);
      connectCalls++; return 7;
    };
    globalThis.__momTCPWrite = (id, data) => {
      writes.push({ id, data: Buffer.from(data) }); return data.byteLength < 65536;
    };
    globalThis.__momHandleClose = (id) => { actions.push(id); };
    globalThis.__momHandleRef = (id, ref) => { actions.push(id, ref); };
    globalThis.__momTCPEnd = (id) => { actions.push(id); };
  });
  test.afterEach(() => {
    for (const name of names) {
      if (saved[name] === undefined) {
        Reflect.deleteProperty(globalThis, name);
      } else { Reflect.set(globalThis, name, saved[name]); }
    }
  });

  /** @param {{autoSelectFamilyAttemptTimeout?: number | null}=} options */
  function socket(options = {}) { return new Socket({ host: "127.0.0.1", port: 1234, ...options }); }

  test("isIP matches native literal semantics without coercing nonstrings", () => {
    const literals = [
      "0.0.0.0", "127.0.0.1", "255.255.255.255", "::", "::1", "2001:db8::1",
      "::ffff:192.0.2.1", "2001:db8::192.0.2.1", "fe80::1%eth0", "fe80::1%zone.with:chars",
      "01.2.3.4", "127.0.0.01", "256.0.0.1", " 127.0.0.1", "127.0.0.1 ", "[::1]",
      "fe80::1%", "fe80::1%bad_zone", "2001:db8:::1", "2001:db8::1\0tail",
    ];
    const calls = [];
    globalThis.__momIsIP = (value) => { calls.push(value); return nodeNet.isIP(value); };
    for (const literal of literals) { assert.equal(isIP(literal), nodeNet.isIP(literal), literal); }
    for (const value of [ null, undefined, 1, {}, [], { toString() { throw new Error("must not coerce"); } }]) {
      assert.equal(isIP(value), 0);
    }
    assert.equal(calls.length, literals.length);
  });

  test("CLI bracketed IPv6 parsing uses the native isIP adapter", (t) => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "mom-native-cli-ip-"));
    t.after(() => fs.rmSync(directory, { recursive: true, force: true }));
    const bundle = path.join(directory, "cli.cjs");
    esbuild.buildSync({ entryPoints: [ path.join(__dirname, "../miner/cli.js") ], outfile: bundle,
      bundle: true, platform: "node", format: "cjs", external: [ "node:*" ],
      alias: { "node:net": path.join(__dirname, "../runtime/net.js") }});
    globalThis.__momIsIP = (value) => nodeNet.isIP(value);
    const parseArgs = require(bundle);
    const opt = { pools: [], pool_ids: { primary: null }, job: { algo: null }};
    /** @type {string[]} */
    const help = [];
    /** @param {string} url @param {number} port @param {boolean} tls
     * @param {string} login @param {string} pass */
    const poolCreate = (url, port, tls, login, pass) => ({ url, port, is_tls: tls, login, pass });
    /** @param {string} [message] @returns {never} */
    const printHelp = (message) => { help.push(message || ""); throw new Error(message); };
    /** @param {string | null | undefined} algo */
    const normalizeAlgoName = (algo) => algo;
    const parsed = parseArgs({
      o: {
        is_config_file: () => false, load_config: () => undefined, opt_help: {}, parse_opt: () => false,
        pool_create: poolCreate, print_help: printHelp,
      }, opt, normalizeAlgoName,
    })([ "node", "mom.js", "mine", "[fe80::1%eth0]:3333tls", "wallet" ], { result_hash_hex: null });
    assert.equal(parsed, "mine");
    assert.deepEqual(opt.pools[0], { url: "fe80::1%eth0", port: 3333, is_tls: true, login: "wallet", pass: "", use_subscribe: false });
    assert.deepEqual(help, []);
  });

  test("forwards and clamps the native family-attempt timeout", () => {
    const client = socket({ autoSelectFamilyAttemptTimeout: 1 });
    assert.equal(connectTimeout, 10); assert.equal(connectCalls, 1);
    dispatch("connect"); assert.equal(client.connecting, false);
  });

  test("rejects invalid family-attempt timeouts before allocating a native handle", () => {
    for (const value of [ 0, -1, 2147483648, NaN, Infinity, /** @type {number} */ (/** @type {unknown} */ ("1000")) ]) {
      assert.throws(() => socket({ autoSelectFamilyAttemptTimeout: value }), { code: "ERR_OUT_OF_RANGE" });
    }
    assert.equal(connectCalls, 0);
  });

  test("connect callback waits for the native completion event", () => {
    let connected = false;
    const client = connect({ host: "127.0.0.1", port: 1234 }, () => { connected = true; });
    assert.equal(connected, false); assert.equal(client.connecting, true);
    dispatch("connect"); assert.equal(connected, true); assert.equal(client.connecting, false);
  });
  test("queued writes retain order before a connect listener writes", () => {
    const client = socket(); client.write("first");
    client.on("connect", () => client.write("second"));
    assert.equal(writes.length, 0); dispatch("connect");
    assert.deepEqual(writes.map((entry) => entry.data.toString()), [ "first", "second" ]);
  });
  test("writes preserve supplied byte ranges and encoding", () => {
    const client = socket(); dispatch("connect");
    client.write(new Uint8Array([ 1, 2, 3 ]).subarray(1)); client.write("é", "latin1");
    assert.deepEqual(writes.map((entry) => [ ...entry.data ]), [[ 2, 3 ], [ 0xe9 ]]);
  });
  test("writes preserve raw bytes for every ArrayBuffer view", () => {
    const client = socket(); dispatch("connect");
    const bytes = Uint8Array.from([ 0xaa, 0xbb, 0xcc ]);
    const words16 = new Uint16Array([ 0x1234 ]);
    const words32 = new Uint32Array([ 0x01020304 ]);
    client.write(new DataView(bytes.buffer, 1, 2));
    client.write(words16); client.write(words32);
    assert.deepEqual(writes.map((entry) => entry.data.toString("hex")), [
      "bbcc",
      Buffer.from(words16.buffer, words16.byteOffset, words16.byteLength).toString("hex"),
      Buffer.from(words32.buffer, words32.byteOffset, words32.byteLength).toString("hex"),
    ]);
  });
  test("writes reject arrays and bare ArrayBuffers", () => {
    const client = socket(); dispatch("connect");
    const array = /** @type {string | Uint8Array} */ (/** @type {unknown} */ ([ 1, 2 ]));
    const buffer = /** @type {string | Uint8Array} */ (/** @type {unknown} */ (new ArrayBuffer(2)));
    assert.throws(() => client.write(array), { code: "ERR_INVALID_ARG_TYPE" });
    assert.throws(() => client.write(buffer), { code: "ERR_INVALID_ARG_TYPE" });
    assert.equal(writes.length, 0);
  });
  test("the standalone Buffer marker cannot turn a plain object into a byte view", t => {
    const polyfill = require("buffer/").Buffer;
    const spoof = { _isBuffer: true, buffer: new ArrayBuffer(2), byteOffset: 0, byteLength: 2 };
    assert.equal(polyfill.isBuffer(spoof), true);
    t.mock.method(Buffer, "isBuffer", polyfill.isBuffer);
    assert.throws(() => bytes(spoof), { code: "ERR_INVALID_ARG_TYPE" });
  });
  test("binary reads expose a Buffer rather than its backing ArrayBuffer", () => {
    const client = socket(); let received;
    client.on("data", (data) => { received = data; });
    dispatch("data", new Uint8Array([ 1, 2, 3 ]).buffer);
    assert.ok(Buffer.isBuffer(received)); assert.deepEqual([ ...received ], [ 1, 2, 3 ]);
  });
  test("split UTF-8 characters do not emit empty string chunks", () => {
    const client = socket().setEncoding("utf8");
    /** @type {string[]} */
    const received = [];
    client.on("data", (data) => received.push(data));
    dispatch("data", new Uint8Array([ 0xc3 ]).buffer);
    assert.deepEqual(received, []);
    dispatch("data", new Uint8Array([ 0xa9 ]).buffer);
    assert.deepEqual(received, [ "é" ]);
  });
  test("EOF flushes incomplete UTF-8 before the end event", () => {
    const client = socket().setEncoding("utf8");
    /** @type {string[]} */
    const received = [];
    client.on("data", (data) => received.push(data)); client.on("end", () => received.push("end"));
    dispatch("data", new Uint8Array([ 0xc3 ]).buffer); dispatch("end");
    assert.deepEqual(received, [ "�", "end" ]);
  });
  test("backpressure drains only after acknowledged writes", () => {
    const client = socket(); dispatch("connect");
    /** @type {string[]} */
    const order = [];
    client.on("drain", () => order.push("drain"));
    assert.equal(client.write(Buffer.alloc(65536), () => order.push("callback")), false);
    assert.equal(client.writableLength, 65536); dispatch("write");
    assert.equal(client.writableLength, 0); assert.deepEqual(order, [ "callback", "drain" ]);
  });
  test("each successful write callback runs once", () => {
    const client = socket(); dispatch("connect"); let count = 0;
    client.write("a", () => count++); client.write("b", () => count++);
    dispatch("write"); dispatch("write"); dispatch("write"); assert.equal(count, 2);
  });
  test("close fails pending callbacks with the first native error", () => {
    const client = socket(), error = Object.assign(new Error("refused"), { code: "ECONNREFUSED" }), later = new Error("later failure");
    /** @type {Error[]} */
    const errors = [];
    let received; client.on("error", (value) => errors.push(value));
    client.write("pending", (value) => { received = value; });
    dispatch("error", error); dispatch("error", later); dispatch("close", true);
    assert.deepEqual(errors, [ error, later ]); assert.equal(received, error); assert.equal(client.destroyed, true);
    assert.equal(client.connecting, false); assert.equal(client.writableLength, 0);
  });
  test("a synchronous write failure does not replace the first socket error", async () => {
    const client = socket(), first = new Error("first failure"), later = new Error("later failure");
    dispatch("connect");
    let received, retried = false;
    client.write("pending", (error) => { received = error; });
    client.on("error", (error) => {
      if (error === first && !retried) {
        retried = true;
        globalThis.__momTCPWrite = () => { throw later; };
        client.write("during error handling");
      }
    });
    dispatch("error", first);
    dispatch("close", true);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(received, first);
    assert.equal(client.failure, first);
  });
  test("end waits for queued writes before requesting native shutdown", () => {
    const client = socket(); client.end("final");
    assert.deepEqual(actions, []); dispatch("connect");
    assert.equal(writes[0]?.data.toString(), "final"); assert.deepEqual(actions, [ 7 ]);
    client.end(); assert.deepEqual(actions, [ 7 ]);
  });
  test("destroy is idempotent and discards stale connection and data events", () => {
    const client = socket(); let connected = 0, received = 0, closed = 0;
    client.on("connect", () => connected++); client.on("data", () => received++); client.on("close", () => closed++);
    assert.equal(client.destroy().destroy(), client); assert.deepEqual(actions, [ 7 ]);
    dispatch("connect"); dispatch("data", new Uint8Array([ 1 ]).buffer);
    dispatch("close", false); dispatch("close", false);
    assert.deepEqual([ connected, received, closed ], [ 0, 0, 1 ]); assert.deepEqual(actions, [ 7 ]);
  });
  test("closed writes return false and report errors asynchronously", async () => {
    const client = socket().destroy(); let error;
    const completed = new Promise((resolve) => {
      assert.equal(client.write("late", (value) => { error = value; resolve(undefined); }), false);
    });
    assert.equal(error, undefined); await completed;
    assert.equal(/** @type {NodeJS.ErrnoException | undefined} */ (error)?.code, "ERR_STREAM_DESTROYED");
  });
  test("native write failures become asynchronous socket errors", async () => {
    const client = socket(); dispatch("connect");
    const error = new Error("native failure");
    globalThis.__momTCPWrite = () => { throw error; };
    const failed = new Promise((resolve) => client.once("error", resolve));
    assert.equal(client.write("data"), false); assert.equal(await failed, error);
    assert.equal(client.destroyed, true); assert.equal(client.writableLength, 0);
  });
  test("queue limits are checked before passing writes to native code", () => {
    const client = socket(); client.writableLength = 32 * 1024 * 1024;
    assert.throws(() => client.write("x"), /32 MiB/); assert.equal(writes.length, 0);
  });
  test("reference changes forward only the private handle and requested state", () => {
    const client = socket(); assert.equal(client.unref().ref(), client);
    assert.deepEqual(actions, [ 7, false, 7, true ]);
  });
  test("tracks readable and writable state across end/destroy and rejects closed writes before parsing bytes", async () => {
    const client = socket();
    assert.equal(client.readable, true); assert.equal(client.writable, true);
    dispatch("end");
    assert.equal(client.readable, false); assert.equal(client.writable, false);
    /** @type {Error | undefined} */
    let callbackError, emittedError;
    client.on("error", (value) => { emittedError = value; });
    const bad = /** @type {string} */ (/** @type {unknown} */ ({}));
    assert.equal(client.write(bad, (value) => { callbackError = value; }), false);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(/** @type {NodeJS.ErrnoException | undefined} */ (callbackError)?.code, "ERR_STREAM_WRITE_AFTER_END");
    assert.equal(emittedError, callbackError);
    assert.equal(writes.length, 0);
    const destroyed = socket().destroy();
    assert.equal(destroyed.readable, false); assert.equal(destroyed.writable, false);
    /** @type {Error | undefined} */
    let destroyedError;
    assert.equal(destroyed.write(bad, (value) => { destroyedError = value; }), false);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(/** @type {NodeJS.ErrnoException | undefined} */ (destroyedError)?.code, "ERR_STREAM_DESTROYED");
  });
});

test.describe("Native event loop C++ lifecycle regressions", {
  skip: process.platform !== "linux",
}, () => {
  const compiler = process.env["CXX"] || "c++";

  test("closeLoop snapshots resources and guarded/drainWorker preserve depth and failure invariants", (t) => {
    const directory = tempDir(t, "mom-event-loop-");
    const source = fs.readFileSync(path.join(__dirname, "../runtime/event-loop.cpp"), "utf8");
    /** @param {string} start @param {string} end */
    const between = (start, end) => {
      const a = source.indexOf(start), b = source.indexOf(end, a);
      assert.ok(a !== -1 && b > a, `Missing slice ${start} .. ${end}`);
      return source.slice(a, b);
    };
    const cpp = path.join(directory, "event-loop-regressions.cpp"), exe = path.join(directory, "event-loop-regressions");
    fs.writeFileSync(cpp, [
      "#include <uv.h>", "#include <array>", "#include <cassert>", "#include <cmath>", "#include <condition_variable>",
      "#include <csignal>", "#include <cstdint>", "#include <cstdio>", "#include <cstdlib>", "#include <cstring>",
      "#include <deque>", "#include <functional>", "#include <map>", "#include <memory>", "#include <mutex>",
      "#include <stdexcept>", "#include <string>", "#include <type_traits>", "#include <variant>", "#include <vector>",
      "namespace facebook::jsi {",
      "class Runtime;",
      "struct String { static String createFromUtf8(Runtime&, const std::string&) { return {}; } };",
      "struct Value { Value() = default; explicit Value(bool) {} Value(String&&) {} template <typename T> explicit Value(T&&) {}",
      "  bool asBool() const { return boolValue; } bool boolValue = false; static Value undefined() { return {}; } };",
      "struct Object { Object() = default; explicit Object(Runtime&) {}",
      "  void setProperty(Runtime&, const char*, Value&&) {} };",
      "struct Function { std::function<Value(Runtime&)> fn; Function() = default;",
      "  template <typename F> explicit Function(F f) : fn([f = std::move(f)](Runtime& rt) -> Value {",
      "    if constexpr (std::is_void_v<std::invoke_result_t<F, Runtime&>>) { f(rt); return Value::undefined(); }",
      "    else { return f(rt); } }) {}",
      "  template <typename... Args> Value call(Runtime& rt, Args&&...) const { return fn ? fn(rt) : Value::undefined(); } };",
      "struct Runtime { std::deque<std::function<void()>> microtasks;",
      "  void drainMicrotasks() { while (!microtasks.empty()) { auto t = std::move(microtasks.front());",
      "    microtasks.pop_front(); t(); } } };",
      "}",
      "using namespace facebook::jsi;",
      "namespace mom::runtime { struct AsyncWorker { virtual ~AsyncWorker() = default; };",
      "enum class EventType { progress, complete, error };",
      "struct WorkerEvent { using Type = EventType; Type type; std::string name;",
      "  std::map<std::string, std::string> values; std::string error; };",
      "struct TlsError : std::runtime_error { std::string code; using std::runtime_error::runtime_error; };",
      "class TlsSession { public: std::string authorizationError() const { return {}; } };",
      "using WorkerFactory = std::unique_ptr<AsyncWorker>(*)(void*);",
      "inline Object errorObject(Runtime& rt, const std::string&) { return Object(rt); } }",
      "namespace mom::runtime::detail { struct Resource; }",
      extractCppBlock(source, "struct SHConsoleContext {") + ";",
      "namespace mom::runtime::detail {",
      "template <typename Handle> void setReferenced(Handle* watcher, bool referenced) {",
      "  auto* h = reinterpret_cast<uv_handle_t*>(watcher); if (referenced) uv_ref(h); else uv_unref(h); }",
      "constexpr size_t maximumConnectAddresses = 64; constexpr uint32_t defaultConnectAttemptTimeout = 250;",
      "struct ConnectAddress { sockaddr_storage storage{}; int family = AF_UNSPEC; };",
      "struct QueuedEvent { mom::runtime::WorkerEvent event; size_t bytes; };",
      extractCppBlock(source, "struct WorkerState {") + ";",
      between("struct TimerResource {", "// libuv read allocator:"),
      extractCppBlock(source, "template <typename Action> void guarded("),
      "void resumeWorkers(SHConsoleContext&) {}",
      "bool outputBlocked(SHConsoleContext&) { return false; }",
      "void emit(Resource&, const char*, Value = Value::undefined()) {}",
      extractCppBlock(source, "void finishClose("),
      extractCppBlock(source, "void close("),
      extractCppBlock(source, "void drainWorker("),
      "} // namespace mom::runtime::detail",
      "namespace mom::runtime {",
      "using namespace detail;",
      extractCppBlock(source, "void closeLoop("),
      "} // namespace mom::runtime",
      "int main() {",
      "  Runtime rt;",
      "  {",
      "    // Bug 1: closeLoop must snapshot resources so synchronous closingHandles == 0 erases do not corrupt.",
      "    SHConsoleContext ctx(rt, nullptr);",
      "    assert(uv_loop_init(&ctx.loop) == 0);",
      "    for (int i = 0; i < 3; ++i) {",
      "      auto tcp = std::make_shared<mom::runtime::detail::Resource>(ctx,",
      "        std::in_place_type<mom::runtime::detail::TcpResource>, Function{});",
      "      ctx.resources.emplace(tcp->id, tcp);",
      "    }",
      "    auto timer = std::make_shared<mom::runtime::detail::Resource>(ctx,",
      "      std::in_place_type<mom::runtime::detail::TimerResource>, Function{});",
      "    assert(uv_timer_init(&ctx.loop, &timer->as<mom::runtime::detail::TimerResource>().timer) == 0);",
      "    timer->handle()->data = timer.get();",
      "    ctx.resources.emplace(timer->id, timer);",
      "    mom::runtime::closeLoop(&ctx);",
      "    assert(ctx.resources.empty());",
      "    assert(uv_loop_close(&ctx.loop) == 0);",
      "  }",
      "  {",
      "    // Bug 2a: guarded() drains nextTicks/microtasks only on the outermost turn (depth == 1).",
      "    SHConsoleContext ctx(rt, nullptr);",
      "    assert(uv_loop_init(&ctx.loop) == 0);",
      "    std::vector<std::string> log;",
      "    mom::runtime::detail::guarded(ctx, [&] {",
      "      ctx.nextTicks.push_back([&] { log.push_back(\"tick\"); });",
      "      rt.microtasks.push_back([&] { log.push_back(\"micro\"); });",
      "      mom::runtime::detail::guarded(ctx, [&] { log.push_back(\"inner\"); });",
      "      log.push_back(\"after-inner\");",
      "    });",
      "    assert((log == std::vector<std::string>{\"inner\", \"after-inner\", \"tick\", \"micro\"}));",
      "    assert(ctx.guardedDepth == 0);",
      "    // Exception in inner guarded() stops loop and skips queued nextTicks/microtasks.",
      "    bool leaked = false;",
      "    mom::runtime::detail::guarded(ctx, [&] {",
      "      ctx.nextTicks.push_back([&] { leaked = true; });",
      "      mom::runtime::detail::guarded(ctx, [&] { throw std::runtime_error(\"boom\"); });",
      "      log.push_back(\"resumed\");",
      "    });",
      "    assert(!leaked && ctx.failure == \"boom\" && ctx.guardedDepth == 0);",
      "    assert(uv_loop_close(&ctx.loop) == 0);",
      "  }",
      "  {",
      "    // Bug 2b: drainWorker() must not invoke worker->error after owner.failure is non-empty.",
      "    SHConsoleContext ctx(rt, nullptr);",
      "    assert(uv_loop_init(&ctx.loop) == 0);",
      "    int errorCalls = 0;",
      "    auto worker = std::make_shared<mom::runtime::detail::Resource>(ctx,",
      "      std::in_place_type<mom::runtime::detail::WorkerResource>,",
      "      Function{[](Runtime&) { throw std::runtime_error(\"callback-fail\"); }});",
      "    auto& wr = worker->as<mom::runtime::detail::WorkerResource>();",
      "    assert(uv_async_init(&ctx.loop, &wr.async, nullptr) == 0);",
      "    worker->handle()->data = worker.get();",
      "    wr.state = std::make_unique<mom::runtime::detail::WorkerState>(Function{},",
      "      Function{[&](Runtime&) { ++errorCalls; }});",
      "    wr.state->events.push_back({{mom::runtime::EventType::progress, \"progress\", {}, {}}, 1});",
      "    wr.state->failed = true;",
      "    ctx.resources.emplace(worker->id, worker);",
      "    mom::runtime::detail::drainWorker(*worker);",
      "    assert(ctx.failure == \"callback-fail\" && errorCalls == 0);",
      "    mom::runtime::closeLoop(&ctx);",
      "    assert(uv_loop_close(&ctx.loop) == 0);",
      "  }",
      "}", "",
    ].join("\n"));
    const build = spawnSync(compiler, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", cpp,
      "-luv", "-o", exe ], { encoding: "utf8", timeout: 30000 });
    assert.equal(build.status, 0, build.error?.message || build.stderr);
    const run = spawnSync(exe, [], { encoding: "utf8", timeout: 30000 });
    assert.equal(run.status, 0, run.error?.message || run.stderr);
  });
});
