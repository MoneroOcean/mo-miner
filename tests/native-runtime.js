"use strict";

const { test, assert, path, assertRows, directoryTest, plainDirectoryTest, read, runFixture, extractBetween,
  extractBlocks, extractCppBlock, mockSocketGlobals, testClosedWrites, fs, spawnSync, assertFields, assertIncludes,
  assertMatches, assertThrowsEach, checkBuildGate, compilePrivateFixture, hostSuite, plainTempDir, readJson,
  rejectCases, runNode, sha256, sourceTests, testCases, testRejections, testRows, testThrows, testValue,
  cppWarnings, expectRun } = require("./common/host-test");
const nodeNet = require("node:net");
const { Socket, connect, isIP } = require("../runtime/net");
const bytes = require("../runtime/bytes");
const esbuild = require("esbuild");
const nodeTls = require("node:tls");
const { TLSSocket } = require("../runtime/tls");
const compilerPolicy = require("../compiler-policy");
const { PROGPOW_ALGOS } = require("../miner/algorithms");

test.describe("Native TCP adapter", { concurrency: false }, () => {
  let dispatch, writes, actions, connectTimeout, connectCalls;

  mockSocketGlobals([ "__momHandleRef", "__momIsIP" ], () => {
    dispatch = undefined; writes = []; actions = []; connectTimeout = undefined; connectCalls = 0;
    globalThis.__momTCPConnect = function(host, port, callback) {
      assert.equal(host, "127.0.0.1"); assert.equal(port, 1234); dispatch = callback;
      connectTimeout = arguments[3];
      connectCalls++; return 7;
    };
    globalThis.__momTCPWrite = (id, data) => {
      writes.push({ id, data: Buffer.from(data) }); return data.byteLength < 65536;
    };
    globalThis.__momHandleClose = (id) => { actions.push(id); };
    globalThis.__momHandleRef = (id, ref) => { actions.push(id, ref); };
    globalThis.__momTCPEnd = (id) => { actions.push(id); };
  });

  function socket(options = {}) { return new Socket({ host: "127.0.0.1", port: 1234, ...options }); }

  function connectedSocket() {
    const client = socket();
    dispatch("connect");
    return client;
  }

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
    assertRows([ null, undefined, 1, {}, [], { toString() { throw new Error("must not coerce"); } }], (value) =>
      assert.equal(isIP(value), 0));
    assert.equal(calls.length, literals.length);
  });

  plainDirectoryTest("CLI bracketed IPv6 parsing uses the native isIP adapter", "mom-native-cli-ip-", (directory) => {
    const bundle = path.join(directory, "cli.cjs");
    esbuild.buildSync({ entryPoints: [ path.join(__dirname, "../miner/cli.js") ], outfile: bundle,
      bundle: true, platform: "node", format: "cjs", external: [ "node:*" ],
      alias: { "node:net": path.join(__dirname, "../runtime/net.js") }});
    globalThis.__momIsIP = (value) => nodeNet.isIP(value);
    const parseArgs = require(bundle);
    const opt = { pools: [], pool_ids: { primary: null }, job: { algo: null }};
    const help = [];
    const poolCreate = (url, port, tls, login, pass) => ({ url, port, is_tls: tls, login, pass });
    const printHelp = (message) => { help.push(message || ""); throw new Error(message); };
    const normalizeAlgoName = (algo) => algo;
    const parsed = parseArgs({
      o: {
        is_config_file: () => false, load_config: () => undefined, parse_opt: () => false,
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
    assertRows([ 0, -1, 2147483648, NaN, Infinity, "1000" ], (value) =>
      assert.throws(() => socket({ autoSelectFamilyAttemptTimeout: value }), { code: "ERR_OUT_OF_RANGE" }));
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
    const client = connectedSocket();
    client.write(new Uint8Array([ 1, 2, 3 ]).subarray(1)); client.write("é", "latin1");
    assert.deepEqual(writes.map((entry) => [ ...entry.data ]), [[ 2, 3 ], [ 0xe9 ]]);
  });
  test("writes preserve raw bytes for every ArrayBuffer view", () => {
    const client = connectedSocket();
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
    const client = connectedSocket();
    const array = [ 1, 2 ];
    const buffer = new ArrayBuffer(2);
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
    const received = [];
    client.on("data", (data) => received.push(data));
    dispatch("data", new Uint8Array([ 0xc3 ]).buffer);
    assert.deepEqual(received, []);
    dispatch("data", new Uint8Array([ 0xa9 ]).buffer);
    assert.deepEqual(received, [ "é" ]);
  });
  test("EOF flushes incomplete UTF-8 before the end event", () => {
    const client = socket().setEncoding("utf8");
    const received = [];
    client.on("data", (data) => received.push(data)); client.on("end", () => received.push("end"));
    dispatch("data", new Uint8Array([ 0xc3 ]).buffer); dispatch("end");
    assert.deepEqual(received, [ "�", "end" ]);
  });
  test("backpressure drains only after acknowledged writes", () => {
    const client = connectedSocket();
    const order = [];
    client.on("drain", () => order.push("drain"));
    assert.equal(client.write(Buffer.alloc(65536), () => order.push("callback")), false);
    assert.equal(client.writableLength, 65536); dispatch("write");
    assert.equal(client.writableLength, 0); assert.deepEqual(order, [ "callback", "drain" ]);
  });
  test("each successful write callback runs once", () => {
    const client = connectedSocket(); let count = 0;
    client.write("a", () => count++); client.write("b", () => count++);
    dispatch("write"); dispatch("write"); dispatch("write"); assert.equal(count, 2);
  });
  test("close fails pending callbacks with the first native error", () => {
    const client = socket(), error = Object.assign(new Error("refused"), { code: "ECONNREFUSED" }), later = new Error("later failure");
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
    assert.equal(error?.code, "ERR_STREAM_DESTROYED");
  });
  test("native write failures become asynchronous socket errors", async () => {
    const client = connectedSocket();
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
  testClosedWrites(socket, () => ({ dispatch, writes, bad: {}}));
});

test.describe("Native event loop C++ lifecycle regressions", {
  skip: process.platform !== "linux",
}, () => {
  directoryTest("closeLoop snapshots resources and guarded/drainWorker preserve depth and failure invariants", "mom-event-loop-", (directory) => {
    const source = read("runtime/event-loop.cpp");
    runFixture(directory, "event-loop-regressions", [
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
      extractBetween(source, "struct TimerResource {", "// libuv read allocator:"),
      extractCppBlock(source, "template <typename Action> void guarded("),
      "void resumeWorkers(SHConsoleContext&) {}",
      "bool outputBlocked(SHConsoleContext&) { return false; }",
      "void emit(Resource&, const char*, Value = Value::undefined()) {}",
      extractBlocks(source, [ "void finishClose(", "void close(", "void drainWorker(" ], "\n"),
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
    ], { flags: [ "-pthread" ], libraries: [ "-luv" ]});
  });
});

{
  const { connect } = require("../runtime/tls");
  const verifyInclude = `#include ${JSON.stringify(path.join(__dirname, "../runtime/tls-verify.h"))}`;

  test.describe("Native certificate verification diagnostics", { skip: process.platform !== "linux" }, () => {
    directoryTest("production error mapping retains certificate failures and rejects unknown errors generically", "mom-tls-errors-", (directory) => {
      const names = [ "INVALID_PURPOSE", "INVALID_CA", "CERT_REVOKED", "CERT_REJECTED", "CERT_UNTRUSTED",
        "CERT_SIGNATURE_FAILURE", "UNABLE_TO_GET_ISSUER_CERT", "PATH_LENGTH_EXCEEDED", "CERT_CHAIN_TOO_LONG",
        "CERT_HAS_EXPIRED", "CERT_NOT_YET_VALID", "DEPTH_ZERO_SELF_SIGNED_CERT", "SELF_SIGNED_CERT_IN_CHAIN" ];
      runFixture(directory, "errors", [
        "#include <cassert>", "#include <cstring>", verifyInclude,
        "using mom::runtime::verificationCode;", "int main(){",
        ...names.map(name => `assert(std::strcmp(verificationCode(X509_V_ERR_${name}),"${name}")==0);`),
        'assert(std::strcmp(verificationCode(X509_V_OK),"")==0);',
        'assert(std::strcmp(verificationCode(X509_V_ERR_HOSTNAME_MISMATCH),"ERR_TLS_CERT_ALTNAME_INVALID")==0);',
        'assert(std::strcmp(verificationCode(X509_V_ERR_IP_ADDRESS_MISMATCH),"ERR_TLS_CERT_ALTNAME_INVALID")==0);',
        'assert(std::strcmp(verificationCode(-1),"CERTIFICATE_VERIFY_FAILED")==0);',
        "}", "",
      ]);
    });

    directoryTest("scoped IPv6 strips the zone only for IP SAN verification", "mom-tls-scoped-ip-", (directory) => {
      const source = read("runtime/tls.cpp");
      assert.match(source, /const auto ip = verificationIp\(hostname\);/);
      const verify = (host, address) => nodeTls.checkServerIdentity(host, { subjectaltname: "IP Address:" + address });
      assert.equal(verify("::1%lo", "0:0:0:0:0:0:0:1"), undefined);
      assert.equal(verify("fe80::1%eth0", "fe80::1"), undefined);
      const scopedIpv4Error = verify("127.0.0.1%eth0", "127.0.0.1");
      assert.ok(scopedIpv4Error);
      assert.equal(scopedIpv4Error.code, "ERR_TLS_CERT_ALTNAME_INVALID");
      runFixture(directory, "scoped-ip", [
        "#include <cassert>", "#include <cstring>", verifyInclude,
        "using mom::runtime::verificationIp;",
        "int main() {",
        "const unsigned char loopback[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1};",
        "const unsigned char linkLocal[16] = {0xfe,0x80,0,0,0,0,0,0,0,0,0,0,0,0,0,1};",
        "auto checkIp = [](const char* host, const unsigned char* expected) {",
        "  const auto ip = verificationIp(host);",
        "  assert(ip && ASN1_STRING_length(ip.get()) == 16);",
        "  assert(std::memcmp(ASN1_STRING_get0_data(ip.get()), expected, 16) == 0);",
        "};",
        'checkIp("::1", loopback);',
        'checkIp("::1%lo", loopback);',
        'checkIp("fe80::1%eth0", linkLocal);',
        "auto extendedScope = verificationIp(\"::1%zone.with:chars\");",
        "assert(extendedScope && ASN1_STRING_length(extendedScope.get()) == 16);",
        "auto ipv4 = verificationIp(\"127.0.0.1\");",
        "assert(ipv4 && ASN1_STRING_length(ipv4.get()) == 4);",
        ...[ "127.0.0.1%eth0", "pool.example", "pool.example%eth0", "::1%", "::1%bad_zone", "::1%lo%eth0" ]
          .map(host => `assert(!verificationIp(${JSON.stringify(host)}));`),
        "}", "",
      ], { libraries: [ "-lcrypto" ]});
    });

    directoryTest("peer certificate fingerprint is Node-compatible uppercase SHA-256", "mom-tls-fingerprint-", (directory) => {
      const certificateFile = path.join(__dirname, "fixtures/tls-localhost-cert.pem"),
        expected = new (require("node:crypto").X509Certificate)(fs.readFileSync(certificateFile)).fingerprint256;
      runFixture(directory, "fingerprint", [
        "#include <openssl/pem.h>", "#include <cassert>", verifyInclude,
        "using mom::runtime::certificateFingerprint256;",
        "int main(int argc, char **argv) {",
        "assert(argc == 2); BIO *input = BIO_new_file(argv[1], \"r\"); assert(input);",
        "X509 *certificate = PEM_read_bio_X509(input, nullptr, nullptr, nullptr); BIO_free(input); assert(certificate);",
        `assert(certificateFingerprint256(certificate) == "${expected}");`,
        "assert(certificateFingerprint256(nullptr).empty()); X509_free(certificate);",
        "}", "",
      ], { libraries: [ "-lcrypto" ], args: [ certificateFile ]});
    });

    directoryTest("extra CA bundle loader handles UTF-8 paths on POSIX and mocked Windows libuv paths", "mom-tls-extra-ca-", (directory) => {
      const certPath = path.join(directory, "ca-é-💎.pem"), oversizedPath = path.join(directory, "large.pem"),
        missingPath = path.join(directory, "missing.pem");
      const certText = "-----BEGIN CERTIFICATE-----\nTEST\n-----END CERTIFICATE-----\n";
      fs.writeFileSync(certPath, certText);
      fs.writeFileSync(oversizedPath, Buffer.alloc(8 * 1024 * 1024 + 1, "x"));

      const extraCaHeaders = [
        "#include <cassert>", "#define MOM_TLS_NO_OPENSSL", verifyInclude,
        "using mom::runtime::readExtraCaBundle; using mom::runtime::TlsError;",
      ];
      const runPosix = runFixture(directory, "extra-posix", [
        ...extraCaHeaders,
        "int main(int argc, char** argv) {",
        "  assert(argc == 4);",
        "  std::string pem;",
        "  unsetenv(\"NODE_EXTRA_CA_CERTS\");",
        "  assert(!readExtraCaBundle(pem));",
        "  setenv(\"NODE_EXTRA_CA_CERTS\", argv[1], 1);",
        "  assert(readExtraCaBundle(pem));",
        "  assert(pem == std::string(" + JSON.stringify(certText) + "));",
        "  pem.clear();",
        "  setenv(\"NODE_EXTRA_CA_CERTS\", argv[2], 1);",
        "  assert(!readExtraCaBundle(pem));",
        "  pem.clear();",
        "  setenv(\"NODE_EXTRA_CA_CERTS\", argv[3], 1);",
        "  bool threw = false;",
        "  try { readExtraCaBundle(pem); } catch (const TlsError& error) {",
        "    threw = std::string(error.what()).find(\"8 MiB\") != std::string::npos;",
        "  }",
        "  assert(threw);",
        "}", "",
      ], { args: [ certPath, missingPath, oversizedPath ]});
      assert.match(runPosix.stderr, /Warning: cannot read NODE_EXTRA_CA_CERTS/);

      // Simulate the Windows libuv path cleanly on Linux to verify non-ACP UTF-8/WTF-8 handling and FD cleanup.
      const winDir = path.join(directory, "win");
      fs.mkdirSync(winDir);
      fs.writeFileSync(path.join(winDir, "uv.h"), [
        "#pragma once", "#include <cstddef>", "#include <cstdint>", "#include <cstring>", "#include <string>",
        "enum { UV_ENOENT = -2, UV_EINVAL = -22, UV_ENOBUFS = -105, UV_FS_O_RDONLY = 0 };",
        "struct uv_fs_t { int unused = 0; };",
        "struct uv_buf_t { char* base; size_t len; };",
        "inline uv_buf_t uv_buf_init(char* b, unsigned l) { return {b, l}; }",
        "struct MockEnv { std::string value; bool present = false; bool forceTooBig = false;",
        "  std::string openedPath, payload; size_t offset = 0; int openCount = 0, closeCount = 0; };",
        "inline MockEnv& mock() { static MockEnv m; return m; }",
        "inline int uv_os_getenv(const char* name, char* buf, size_t* size) {",
        "  assert(std::strcmp(name, \"NODE_EXTRA_CA_CERTS\") == 0);",
        "  if (!mock().present) return UV_ENOENT;",
        "  if (*size <= mock().value.size()) { *size = mock().value.size() + 1; return UV_ENOBUFS; }",
        "  std::memcpy(buf, mock().value.data(), mock().value.size());",
        "  buf[mock().value.size()] = '\\0'; *size = mock().value.size(); return 0;",
        "}",
        "inline int uv_fs_open(void*, uv_fs_t*, const char* path, int, int, void*) {",
        "  mock().openedPath = path; mock().offset = 0; ++mock().openCount; return 7;",
        "}",
        "inline ssize_t uv_fs_read(void*, uv_fs_t*, int fd, const uv_buf_t* buf, unsigned, int64_t, void*) {",
        "  assert(fd == 7);",
        "  if (mock().forceTooBig) { size_t n = buf->len; std::memset(buf->base, 'a', n); return static_cast<ssize_t>(n); }",
        "  size_t rem = mock().payload.size() - mock().offset; if (!rem) return 0;",
        "  size_t n = rem < buf->len ? rem : buf->len; std::memcpy(buf->base, mock().payload.data() + mock().offset, n);",
        "  mock().offset += n; return static_cast<ssize_t>(n);",
        "}",
        "inline int uv_fs_close(void*, uv_fs_t*, int fd, void*) { assert(fd == 7); ++mock().closeCount; return 0; }",
        "inline void uv_fs_req_cleanup(uv_fs_t*) {}", "",
      ].join("\n"));
      runFixture(directory, "extra-win", [
        ...extraCaHeaders,
        "int main() {",
        "  std::string pem;",
        "  assert(!readExtraCaBundle(pem));",
        "  assert(mock().openCount == 0);",
        "  std::string longUtf8Path = std::string(\"C:\\\\Users\\\\é-💎\\\\\") + std::string(300, 'x') + \"\\\\ca.pem\";",
        "  mock().present = true; mock().value = longUtf8Path; mock().payload = \"CERT-é-💎\";",
        "  assert(readExtraCaBundle(pem));",
        "  assert(mock().openedPath == longUtf8Path && pem == \"CERT-é-💎\" && mock().closeCount == 1);",
        "  pem.clear(); mock().forceTooBig = true;",
        "  bool threw = false;",
        "  try { readExtraCaBundle(pem); } catch (const TlsError&) { threw = true; }",
        "  assert(threw && mock().closeCount == 2);",
        "}", "",
      ], { flags: [ "-D_WIN32", "-I", winDir ]});
    });
  });

  test.describe("Native TLS adapter", { concurrency: false }, () => {
    let dispatch, configuration, writes, closes, endings;

    mockSocketGlobals([ "__momTLSConfigure" ], () => {
      dispatch = undefined; configuration = []; writes = []; closes = []; endings = [];
      globalThis.__momTCPConnect = (_host, _port, callback) => { dispatch = callback; return 9; };
      globalThis.__momTLSConfigure = (...args) => { configuration = args; };
      globalThis.__momTCPWrite = (_id, data) => { writes.push(Buffer.from(data).toString()); return true; };
      globalThis.__momHandleClose = (id) => { closes.push(id); };
      globalThis.__momTCPEnd = (id) => { endings.push(id); };
    });

    function socket(options = {}) { return new TLSSocket({ host: "127.0.0.1", port: 1234, ...options }); }

    function checkCa(ca, expected) {
      const client = socket({ ca });
      assert.equal(client.encrypted, true);
      assert.equal(configuration[4], expected);
    }

    function secure(authorized = true, authorizationError = "", fingerprint256 = "") {
      dispatch("secureConnect", { authorized, authorizationError, fingerprint256 });
    }

    test("default certificate verification is enabled without implicit SNI", () => {
      socket(); assert.deepEqual(configuration, [ 9, "127.0.0.1", "", true, null ]);
    });
    test("verification can only be disabled explicitly", () => {
      const client = socket({ rejectUnauthorized: false });
      assert.equal(client.encrypted, true);
      assert.equal(configuration[3], false);
    });
    test("explicit servername controls both SNI and verified peer identity", () => {
      const client = socket({ servername: "pool.example" });
      assert.equal(client.encrypted, true);
      assert.deepEqual(configuration.slice(1, 3), [ "pool.example", "pool.example" ]);
    });
    test("custom CA text and Buffer arrays preserve PEM contents", () => {
      checkCa([ "first", Buffer.from("second") ], "first\nsecond");
    });
    test("typed-array and DataView CAs preserve their exact byte ranges", () => {
      const first = Uint8Array.from([ 120, 102, 105, 114, 115, 116, 121 ]);
      checkCa(new Uint8Array(first.buffer, 1, 5), "first");
      const second = Uint8Array.from([ 120, 115, 101, 99, 111, 110, 100, 121 ]);
      checkCa(new DataView(second.buffer, 1, 6), "second");
    });
    test("invalid CA types fail and release the pending TCP handle", () => {
      assert.throws(() => socket({ ca: 42 }), TypeError);
      assert.deepEqual(closes, [ 9 ]);
    });
    test("native TLS initialization failures release pending TCP ownership", () => {
      globalThis.__momTLSConfigure = () => { throw new Error("configuration failed"); };
      assert.throws(socket, /configuration failed/); assert.deepEqual(closes, [ 9 ]);
    });
    test("writes queued before and during TCP connect cannot precede secureConnect", () => {
      const client = socket(); client.write("before");
      client.on("connect", () => client.write("during"));
      dispatch("connect"); assert.deepEqual(writes, []); assert.equal(client.connecting, false);
      secure(); assert.deepEqual(writes, [ "before", "during" ]); assert.equal(client.authorized, true);
    });
    test("getPeerCertificate is empty until secureConnect and exposes the SHA-256 pin before listeners", () => {
      const client = socket(), fingerprint256 = "AA:BB";
      let observed;
      assert.deepEqual(client.getPeerCertificate(), {});
      client.once("secureConnect", () => { observed = client.getPeerCertificate(); });
      secure(true, "", fingerprint256);
      assert.deepEqual(observed, { fingerprint256 });
      assert.deepEqual(client.getPeerCertificate(), { fingerprint256 });
    });
    test("missing peer fingerprint remains visibly absent for fail-closed pin checks", () => {
      const client = socket();
      secure(true, "");
      assert.deepEqual(client.getPeerCertificate(), { fingerprint256: "" });
    });
    test("TLS connect callback waits for authentication, not raw TCP", () => {
      let count = 0; connect({ host: "127.0.0.1", port: 1234 }, () => count++);
      dispatch("connect"); assert.equal(count, 0); secure(); assert.equal(count, 1);
    });
    test("unauthorized but explicitly permitted connections retain failure metadata", () => {
      const client = socket(); secure(false, "DEPTH_ZERO_SELF_SIGNED_CERT");
      assert.equal(client.authorized, false); assert.equal(client.ready(), true);
      assert.equal(client.authorizationError, "DEPTH_ZERO_SELF_SIGNED_CERT");
    });
    test("certificate rejection metadata is observable on the failed socket", () => {
      const client = socket(); client.on("error", () => undefined);
      dispatch("error", Object.assign(new Error("certificate failed"), { authorizationError: "CERT_HAS_EXPIRED" }));
      assert.equal(client.authorizationError, "CERT_HAS_EXPIRED"); assert.equal(client.ready(), false);
    });
    test("end waits for authentication and all pre-handshake writes", () => {
      const client = socket(); client.end("final"); dispatch("connect");
      assert.deepEqual(writes, []); assert.deepEqual(endings, []);
      secure(); assert.deepEqual(writes, [ "final" ]); assert.deepEqual(endings, [ 9 ]);
    });
    test("cancelling a handshake cannot resurrect it through a stale secure event", () => {
      const client = socket(); client.write("secret"); client.destroy(); secure();
      assert.deepEqual(writes, []); assert.equal(client.ready(), false); assert.equal(client.destroyed, true);
    });
    test("closed TLS sockets ignore duplicate close and stale handshake events", () => {
      const client = socket(); let secureCount = 0, connectCount = 0, closeCount = 0;
      client.on("secureConnect", () => secureCount++); client.on("connect", () => connectCount++);
      client.on("close", () => closeCount++);
      dispatch("close", false); secure(); dispatch("connect"); dispatch("close", false);
      assert.deepEqual([ secureCount, connectCount, closeCount ], [ 0, 0, 1 ]);
      assert.deepEqual(writes, []);
    });
    test("application data before authentication is an explicit fatal bridge error", () => {
      socket(); assert.throws(() => dispatch("data", new ArrayBuffer(1)), /before authentication/);
    });
    testClosedWrites(socket, () => ({ dispatch, writes, bad: 123 }));
  });
}

const read_1 = (file) => fs.readFileSync(path.join(__dirname, "..", file), "utf8");
const runtime = read_1("runtime/adaptivecpp-static.patch"), jit = read_1("runtime/adaptivecpp-jit.patch");
const added = (patch) => patch.split("\n").filter((line) => /^\+(?!\+)/.test(line)).map((line) => line.slice(1)).join("\n");
const patchBlock = (patch, file) =>
  patch.split(/(?=^diff --git )/m).find((part) => part.startsWith(`diff --git a/${file} `)) || "";

test.describe("Native kernel route policy without addon files", { concurrency: false }, () => {
  test.beforeEach((t) => {
    assert.ok("mock" in t && "after" in t);
    compilerPolicy.selection("octopus", "amd", "linux"); // Prime only the maintained policy table, before blocking addon lookup.
    const previous = globalThis.__momNativeCore;
    globalThis.__momNativeCore = { AsyncWorker: class {sendToCpp() { throw new Error("Policy test must not dispatch work"); }} };
    t.after(() => { globalThis.__momNativeCore = previous; });
    t.mock.method(fs, "existsSync", () => { throw new Error("Native kernel policy attempted addon/runtime filesystem admission"); });
  });
  const cuda = { MOM_SYCL_COMPILER: "acpp-cuda", ACPP_VISIBILITY_MASK: "cuda" };
  const nvidia = { MOM_GPU_BACKEND: "nvidia", MOM_NVIDIA_COMPUTE_CAPABILITY: "120" };
  for (const algo of [ "octopus", "walahash", "xelishashv3" ]) {
    for (const backend of [ "auto", "sycl", "sycl-native" ]) {
      test(`${algo} ${backend} derives the shared kernel flag without a worker addon`, () => {
        const env = compilerPolicy.workerEnv(algo, { MOM_GPU_BACKEND: "amd" }, "linux", backend);
        const effective = backend === "auto" ? compilerPolicy.selection(algo, "amd", "linux")?.backend : backend;
        assertFields(env, {
          [`MOM_${algo.toUpperCase()}_SYCL_NATIVE`]: effective === "sycl-native" ? "1" : "0",
          ACPP_VISIBILITY_MASK: "hip", MOM_SYCL_COMPILER: "acpp-hip", MOM_NATIVE_PATH: undefined, LD_LIBRARY_PATH: undefined,
        });
      });
    }
  }
  function nativeOctopus(name, extra, expected, platform = "linux") {
    test(name, () => assertFields(compilerPolicy.workerEnv("octopus",
      { MOM_GPU_BACKEND: "amd", ...extra }, platform, "sycl-native"), expected));
  }
  nativeOctopus("native mode ignores an inherited Engineering addon override, not kernel selection",
    { MOM_NATIVE_PATH: "/absent/mom.node" }, { MOM_OCTOPUS_SYCL_NATIVE: "1", MOM_NATIVE_PATH: undefined });
  testThrows("native mode keeps transport validation even though no library needs loading",
    () => compilerPolicy.workerEnv("octopus", { MOM_GPU_BACKEND: "amd" }, "linux", "sycl-opencl"), /incompatible/);
  nativeOctopus("native mode preserves isolated device selection", { MOM_GPU_INDEX: "1" },
    { HIP_VISIBLE_DEVICES: "1", MOM_GPU_INDEX: "0", ACPP_VISIBILITY_MASK: "hip" });
  nativeOctopus("native Windows Intel routes preserve selectors without DLL search paths", { MOM_GPU_BACKEND: "intel" }, {
    MOM_OCTOPUS_SYCL_NATIVE: "1", ONEAPI_DEVICE_SELECTOR: "level_zero:gpu", MOM_SYCL_COMPILER: "oneapi",
    UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS: "1", PATH: undefined,
  }, "win32");
  testCases([
    [ "CN/GPU on modern NVIDIA retains its DPC++ worker without external metadata commands", "cn/gpu", "120",
      { MOM_SYCL_COMPILER: "dpcpp", ONEAPI_DEVICE_SELECTOR: "cuda:gpu" }],
    [ "older NVIDIA retains its AdaptiveCpp compatibility worker key", "c30", "70", cuda ],
    [ "portable Nexa selection keeps its compiler/image ABI rather than the native field image", "nexapow", "120", cuda, "sycl" ],
  ], (_t, algo, capability, expected, backend) =>
    assertFields(compilerPolicy.workerEnv(algo, { ...nvidia, MOM_NVIDIA_COMPUTE_CAPABILITY: capability }, "linux", backend), expected));
  test("native ProgPoW workers preserve the selected CUDA device through AdaptiveCpp", () => {
    const input = { ...nvidia, MOM_GPU_INDEX: "1" };
    for (const platform of [ "linux", "win32" ]) {
      assertRows(PROGPOW_ALGOS, (algo) => assertFields(compilerPolicy.workerEnv(algo, input, platform),
        { ...cuda, CUDA_VISIBLE_DEVICES: "1", MOM_GPU_INDEX: "0", ONEAPI_DEVICE_SELECTOR: undefined }, `${algo} ${platform}`));
    }
  });
  test("native control discovery uses the same compiler policy without selecting an addon", () => {
    const env = compilerPolicy.workerEnv("__control__", { MOM_GPU_BACKEND: "amd" }, "linux");
    assert.equal(env["MOM_SYCL_COMPILER"], "acpp-hip"); assert.equal(env["MOM_NATIVE_PATH"], undefined);
    assert.match(read_1("mom.js"), /globalThis\.__momNativeCore !== undefined \|\| !process\.env\["MOM_NATIVE_PATH"\]/);
  });
  testValue("CPU-only workers do not inherit a manufactured GPU compiler selection",
    assert.deepEqual, () => compilerPolicy.workerEnv("rx/0", {}, "linux"), {});
  test("Engineering keeps its intentional explicit-addon override", () => {
    globalThis.__momNativeCore = undefined;
    assert.deepEqual(compilerPolicy.workerEnv("octopus", { MOM_GPU_BACKEND: "amd", MOM_NATIVE_PATH: "/explicit/mom.node" }, "linux", "sycl-native"), {});
  });
});

test.describe("Static SYCL build policy", () => {
  sourceTests(added(runtime), [
    [ "static runtime remains opt-in", /option\(ACPP_STATIC_RUNTIME [^\n]* OFF\)/ ],
    [ "the static registry retains the CPU backend required for host-memory support",
      /foreach\(backend omp cuda hip ze ocl metal vk\)/, /WITH_CPU_BACKEND.*OFF/ ],
    [ "explicit legacy compiler profiles persist through automatic regeneration",
      /set\(ACPP_COMPILER_FEATURE_PROFILE "custom-deprecated" CACHE STRING [^\n]* FORCE\)/ ],
    [ "custom feature values are initialized only when absent",
      /foreach\(feature SSCP_COMPILER STDPAR_COMPILER ACCELERATED_CPU\)\s+if\(NOT DEFINED ACPP_CUSTOM_PROFILE_WITH_\$\{feature\}\)/ ],
  ]);
  test("Windows static CPU support executes as a direct profile without a public sequential option", t => {
    const cmake = patchBlock(runtime, "CMakeLists.txt");
    const cpuCmake = added(patchBlock(runtime, "src/runtime/CMakeLists.txt"));
    assert.match(cpuCmake, /if\(ACPP_STATIC_RUNTIME AND WIN32\)[\s\S]*set\(OMP_COMPILE_FLAGS\)[\s\S]*set\(OMP_TARGET\)/);
    assert.match(cpuCmake, /elseif\(TARGET omp AND ACPP_LLVM_COMPONENT\)/);
    assert.doesNotMatch(runtime, /ACPP_OMP_SEQUENTIAL/);

    // Execute the exact added profile blocks. The untouched source sentinel is
    // retained for Windows shared and Linux static configurations.
    const profileBlocks = added(cmake).match(/if\(ACPP_STATIC_RUNTIME AND WIN32\)[\s\S]*?endif\(\)/g) || [];
    assert.equal(profileBlocks.length, 2);
    const original = {
      DEFAULT_OMP_FLAG: "-fopenmp", OMP_LINK_LINE: "stale-omp-link",
      SEQUENTIAL_LINK_LINE: "stale-sequential-link", OMP_CXX_FLAGS: "stale-omp-flags"
    };
    const executeProfile = (staticRuntime, windows) => {
      const directory = plainTempDir(t, "mom-acpp-static-profile-");
      const script = path.join(directory, "profile.cmake");
      const result = path.join(directory, "result.txt").replaceAll("\\", "/");
      const body = [
        `set(ACPP_STATIC_RUNTIME ${staticRuntime ? "ON" : "OFF"})`,
        `set(WIN32 ${windows ? "TRUE" : "FALSE"})`,
        `set(DEFAULT_OMP_FLAG "${original.DEFAULT_OMP_FLAG}")`,
        `set(OMP_LINK_LINE "${original.OMP_LINK_LINE}" CACHE STRING "fixture" FORCE)`,
        `set(SEQUENTIAL_LINK_LINE "${original.SEQUENTIAL_LINK_LINE}" CACHE STRING "fixture" FORCE)`,
        `set(OMP_CXX_FLAGS "${original.OMP_CXX_FLAGS}" CACHE STRING "fixture" FORCE)`,
        ...profileBlocks,
        "get_property(omp_link CACHE OMP_LINK_LINE PROPERTY VALUE)",
        "get_property(sequential_link CACHE SEQUENTIAL_LINK_LINE PROPERTY VALUE)",
        "get_property(omp_flags CACHE OMP_CXX_FLAGS PROPERTY VALUE)",
        `file(WRITE "${result}" "DEFAULT_OMP_FLAG=\${DEFAULT_OMP_FLAG}\\nOMP_LINK_LINE=\${omp_link}\\nSEQUENTIAL_LINK_LINE=\${sequential_link}\\nOMP_CXX_FLAGS=\${omp_flags}\\n")`
      ].join("\n");
      fs.writeFileSync(script, body);
      expectRun("cmake", [ "-P", script ], { timeout: 30000 });
      return Object.fromEntries(fs.readFileSync(result, "utf8").trim().split(/\r?\n/).map(line => {
        const [ key, ...value ] = line.split("=");
        return [ key, value.join("=") ];
      }));
    };
    assert.deepEqual(executeProfile(true, true), {
      DEFAULT_OMP_FLAG: "", OMP_LINK_LINE: "", SEQUENTIAL_LINK_LINE: "",
      OMP_CXX_FLAGS: "-D_ENABLE_EXTENDED_ALIGNED_STORAGE"
    });
    assert.deepEqual(executeProfile(false, true), original);
    assert.deepEqual(executeProfile(true, false), original);
  });
  test("the Windows OMP sources guard the header and use a real host CPU fallback", () => {
    const manager = added(patchBlock(runtime, "src/runtime/omp/omp_hardware_manager.cpp"));
    const queue = patchBlock(runtime, "src/runtime/omp/omp_queue.cpp");
    assertMatches(manager, [ /#include <thread>/, /#ifdef _OPENMP\s+#include <omp\.h>\s+#endif/,
      /std::thread::hardware_concurrency\(\)/, /return n \? n : 1/ ]);
    assert.match(queue, /\+#ifdef _OPENMP\n #include <omp\.h>\n\+#endif/);
  });
  test("the direct profile remains applicable only to the pinned AdaptiveCpp source", () => {
    assert.equal(require("../scripts/native-sycl-inputs").syclRevision, "da2463e45aa90aa36306c45abcfc05b87de51bc6");
    assert.match(patchBlock(runtime, "CMakeLists.txt"), /if\(ACPP_STATIC_RUNTIME AND WIN32\)/);
    assert.match(patchBlock(runtime, "src/runtime/CMakeLists.txt"), /if\(ACPP_STATIC_RUNTIME AND WIN32\)/);
    assertRows([ "src/runtime/omp/omp_hardware_manager.cpp", "src/runtime/omp/omp_queue.cpp" ], (file) =>
      assert.match(patchBlock(runtime, file), /#ifdef _OPENMP/));
  });
  test("static AMDGPU JIT links and registers its inline assembly parser", () => {
    const backend = "src/compiler/llvm-to-backend/";
    assert.match(added(patchBlock(jit, backend + "CMakeLists.txt")), /llvm_config\(llvm-to-amdgpu\b[^)]*\bamdgpuasmparser\b/);
    assert.match(added(patchBlock(jit, backend + "amdgpu/LLVMToAmdgpu.cpp")), /LLVMInitializeAMDGPUAsmParser\(\)/);
  });
  test("static CUDA uses its application-runtime archive without a mandatory driver import", () => {
    assert.match(added(jit), /if\(ACPP_STATIC_RUNTIME\)\s+set\(CUDA_LIBS CUDA::cudart_static\)/);
    assert.doesNotMatch(read_1("scripts/native-sycl-inputs.js"), /CUDA_cuda_driver_LIBRARY|"-lcuda"/);
  });
  testValue("shared CUDA keeps the existing runtime target",
    assert.match, () => jit, / set\(CUDA_LIBS CUDA::cudart CUDA::cuda_driver\)/);
  sourceTests(added(jit), [
    [ "resource headers depend on the generator and both bitcode libraries",
      /DEPENDS "\$\{ACPP_RESOURCE_GENERATOR\}" "\$\{ptx_builtins\}" "\$\{ptx_libdevice\}"/ ],
    [ "generated resources are compiler inputs with quoted non-shell arguments",
      [ /VERBATIM\)/, /target_sources\(llvm-to-ptx PRIVATE "\$\{ptx_resources\}"\)/ ]],
    [ "the existing runtime factory supplies its linked immutable libraries",
      [ /translator->provideBitcodeLibraryResolver\(/, /return embedded_resource\(Name\)/ ]],
    [ "static compilers cannot fall back to a disk library resolver",
      [ /Static JIT requires an embedded bitcode-library resolver/, /Missing embedded bitcode library:/ ]],
  ]);
  testCases([
    [ "the CUDA runtime lane refuses implicit execution before any device access", "cuda", 15000, {}],
    [ "the combined runtime also requires build-only admission before any tool or device access", "cuda-hip", 5000, { PATH: "/unavailable" }],
  ], (_t, backend, timeout, extra) => {
    const env = { ...process.env, MOM_AOT_SYCL_BACKEND: backend, MOM_AOT_BUILD_ONLY: "0", ...extra };
    const result = runNode("scripts/native-sycl-inputs.js", [], { env, timeout });
    assert.equal(result.status, 1);
    assert.match(result.stderr, /verify fresh ownership/);
    assert.doesNotMatch(result.stdout, /Static SYCL evidence/);
    if (extra.PATH) { assert.doesNotMatch(result.stderr, /ENOENT|spawn/); }
  });
  sourceTests(read_1("scripts/native-sycl-inputs.js"), [
    [ "per-backend factories stay isolated on the combined runtime cache", [
      /validateStaticSyclBackendCache\(cache, backend\)/, /const backends = backend\.split\("-"\)/,
      /\.\.\.backends\.map\(\(name\) => path\.join\(build, `src\/runtime\/librt-backend-\$\{name\}\.a`\)\)/ ]],
    [ "a runtime archive cache cannot silently come from another source tree",
      [ /CMAKE_HOME_DIRECTORY:INTERNAL/, /fs\.realpathSync\(configuredSource\) !== fs\.realpathSync\(source\)/ ]],
    [ "complete GPU builds retain the reviewed resource generator and SSCP-only admission",
      [ /ACPP_RESOURCE_GENERATOR:FILEPATH/, /\[\s*"STDPAR_COMPILER", "ACCELERATED_CPU"\s*\]\.some/ ]],
  ]);
});

hostSuite("Optional native CUDA driver boundary", "mom-driver-boundary-", local => {
  test.before(() => {
    const block = patchBlock(jit, "include/hipSYCL/runtime/cuda/cuda_driver.hpp");
    assert.ok(block, "Missing reviewed driver boundary");
    fs.writeFileSync(local("cuda_driver.hpp"), added(block) + "\n");
    // Empty SDK includes deliberately prevent the test from using installed CUDA/driver files.
    for (const name of [ "cuda_runtime_api.h", "cuda.h", "cudaTypedefs.h" ]) { fs.writeFileSync(local(name), ""); }
    for (const mode of [ "static", "shared" ]) {
      compilePrivateFixture(local(), "cuda-driver.cpp", mode,
        mode === "static" ? [ ...cppWarnings, "-DACPP_STATIC_RUNTIME" ] : cppWarnings);
    }
  });
  const shared = /queries=0 launches=20/;
  testCases([
    [ "four stable ABIs forward every argument and cache each lookup", "static", "success", /queries=4 launches=20/ ],
    [ "a missing driver is cached and never dereferenced", "static", "no-driver", /launches=0/ ],
    [ "success with a null function fails closed", "static", "null", /launches=0/ ],
    [ "lookup failure rejects even a non-null returned pointer", "static", "query-error", /launches=0/ ],
    [ "symbol-status failure rejects even a non-null returned pointer", "static", "status-error", /launches=0/ ],
    [ "actual driver-call errors propagate unchanged", "static", "call-error", /launches=20/ ],
    [ "shared mode retains direct calls without runtime lookups", "shared", "success", shared ],
    [ "shared mode error propagation is unchanged", "shared", "call-error", shared ],
    [ "shared mode is independent of native lookup failures", "shared", "no-driver", shared ],
  ], (_t, mode, scenario, stdout) => expectRun(local(mode), [ scenario ], { timeout: 5000, stdout }));
  testRows("both real ACPP call sites route through the same boundary",
    [ "cuModuleLoadDataEx", "cuModuleUnload", "cuModuleGetFunction", "cuLaunchKernel" ],
    (name) => assert.match(added(jit), new RegExp(`cuda_driver::${name}\\(`)));
});

test.describe("Static DPC++ core build admission", () => {
  const { pins, sdkIdentity } = require("../scripts/native-dpcpp-pins");
  const version = `clang version 23.0.0git (https://github.com/intel/llvm ${pins.source})`;
  test("the matching Engineering SDK/source/archive pair is admitted", () => {
    sdkIdentity(version, pins.sdk + "\n");
  });
  testRejections("a matching banner cannot bypass an absent or different archive receipt",
    receipt => sdkIdentity(version, receipt), () => [ "", "0".repeat(64), pins.sdk.slice(1) ], /pinned/);
  rejectCases(banner => sdkIdentity(banner, pins.sdk), /pinned/, [
    [ "an archive receipt cannot bypass a different compiler source revision", version.replace(pins.source, "0".repeat(40)) ],
    [ "a compiler upgrade is not silently treated as the qualified ABI", version.replace("23.0.0git", "24.0.0git") ],
  ]);
  test("build-only admission precedes tool lookup and all input access", () => checkBuildGate("native-dpcpp-pins.js"));
  testRows("relative and CMake-metacharacter paths fail before output mutation",
    [ "relative", "/tmp/injection;target", "/tmp/$expression", "/tmp/new\nline", '/tmp/quote"' ],
    (unsafe) => checkBuildGate("native-dpcpp-pins.js", [ unsafe, "/sdk", "/emhash", "/umf", "/unavailable/output" ],
      { MOM_AOT_BUILD_ONLY: "1" }, /Usage:/, /Input query|ENOENT|mkdir/));
  sourceTests(read_1("tests/native/dpcpp-static/CMakeLists.txt"), [
    [ "the complete host object target is reused without a second runtime source registry",
      [ /add_subdirectory\("\$\{SYCL_SOURCE_DIR\}\/source" runtime\)/, /STATIC \$<TARGET_OBJECTS:sycl_object>/ ],
      /SYCL_COMMON_SOURCES|\bfile\(\s*GLOB(?:_RECURSE)?\b/ ],
    [ "whole-archive and no-GC linking expose missing static dependencies",
      [ /--whole-archive mom-sycl-static/, /--no-gc-sections/, /-static-libstdc\+\+ -static-libgcc/ ]],
    [ "the baseline disables adapters and does not fetch mutable build inputs", [
      /UR_BUILD_ADAPTER_\$\{backend\} OFF CACHE BOOL "" FORCE/, /set\(FETCHCONTENT_FULLY_DISCONNECTED ON/, /set\(UR_USE_EXTERNAL_UMF OFF/,
    ]],
  ]);
  test("the experiment never becomes the Engineering or normal release entrypoint", () => {
    for (const file of [ "scripts/dev.js", "scripts/build-release.js" ]) { assert.doesNotMatch(read_1(file), /native-dpcpp-pins/); }
    assert.doesNotMatch(read_1("scripts/native-dpcpp-pins.js"), /capture\(executable|build\(executable|nvidia-smi/);
  });
  test("the static runtime keeps the source compiler disabled for every adapter", () => {
    const cmake = read_1("tests/native/dpcpp-static/CMakeLists.txt");
    assert.deepEqual(cmake.match(/set\(SYCL_ENABLE_EXTENSION_JIT\b[^)]*\)/g), [ "set(SYCL_ENABLE_EXTENSION_JIT OFF)" ]);
    assert.doesNotMatch(cmake, /sycl-jit|SYCL_JIT_STATIC|MOM_DPCPP_JIT_/);
    const proof = read_1("tests/reference/native-dpcpp-static.cpp");
    assert.match(proof, /sycl::device device\{sycl::gpu_selector_v\}/);
    assert.doesNotMatch(proof, /jit_compiler|compileSYCL/);
  });
  test("ProgPoW specializes the compiled device code in both compiler families", () => {
    const program = read_1("sycl/kawpow/program.inc"), state = read_1("sycl/kawpow/state.inc"), kernel = read_1("sycl/kawpow/kawpow.cpp");
    assert.match(program, /#include "device\.inc"/);
    assert.match(read_1("sycl/kawpow/device.inc"), /#include "keccak\.inc"/);
    assert.match(state, /set_specialization_constant<kawpow_program_id>/);
    assertMatches(kernel, [ /get_specialization_constant<kawpow_program_id>/, /sycl::specialized<KawpowProgram>/ ]);
    assertRows([ program, state, kernel ], (source) =>
      assert.doesNotMatch(source, /create_kernel_bundle_from_source|ext_oneapi_get_kernel\(|#include "jit\.inc"/));
  });
});

test.describe("Static DPC++ adapter build admission", () => {
  const { adapterInputs } = require("../scripts/native-dpcpp-pins");
  const roots = { MOM_AOT_DPCPP_LEVEL_ZERO_SOURCE: "/loader", MOM_AOT_DPCPP_COMPUTE_HEADERS: "/headers", MOM_AOT_DPCPP_HWLOC_SOURCE: "/hwloc" };
  const select = (adapter, overrides) => adapterInputs({ ...roots, ...overrides, MOM_AOT_DPCPP_ADAPTER: adapter });
  test("no adapter is selected implicitly", () => { assert.equal(adapterInputs({}), null); });
  rejectCases(select, /explicitly/, [
    [ "explicit none still rejects inherited adapter roots", "none" ],
    [ "unknown adapter sets and dynamic profiles fail closed", "auto", "cuda", "level_zero,cuda", "level_zero ", "shared" ],
  ]);
  testValue("one complete reviewed Level Zero profile is admitted",
    assert.deepEqual, () => select("level_zero"), { levelZero: "/loader", computeHeaders: "/headers", hwloc: "/hwloc" });
  for (const name of Object.keys(roots)) {
    testThrows(`missing ${name} cannot partially enable an adapter`,
      () => select("level_zero", { [name]: undefined }), /all three/);
  }
  testRejections("unsafe source values cannot reach CMake interpolation",
    value => select("level_zero", { MOM_AOT_DPCPP_LEVEL_ZERO_SOURCE: value }),
    [ "relative", "/tmp/a;b", "/tmp/$variable", "/tmp/line\nfeed" ], /absolute/);
  const pins = read_1("scripts/native-dpcpp-pins.js"), cmake = read_1("tests/native/dpcpp-static/CMakeLists.txt");
  testCases([
    [ "hwloc generation mutates a private git snapshot, not the pinned input", pins,
      /\(hwloc\), "archive", "--format=tar"/, /MOM_DPCPP_HWLOC: snapshot/ ],
    [ "static UMF and hwloc cannot inherit a stale shared-runtime setting", cmake,
      /set\(UMF_STATIC_LEVEL_ZERO ON CACHE BOOL "" FORCE\)/, /set\(UMF_LINK_HWLOC_STATICALLY ON CACHE BOOL "" FORCE\)/ ],
  ], (_t, source, ...patterns) => assertMatches(source, patterns));
  test("the native loader archives full discovery, not a shared-loader dispatch stub", () => {
    assert.match(cmake, /set\(MOM_EMBEDDED_LEVEL_ZERO ON CACHE BOOL "" FORCE\)/);
    const patch = added(read_1("runtime/level-zero-static-complete.patch"));
    assert.match(patch, /if \(NOT MOM_EMBEDDED_LEVEL_ZERO\)[\s\S]*add_definitions\(-DL0_STATIC_LOADER_BUILD/);
    assert.match(patch, /if \(NOT BUILD_STATIC OR MOM_EMBEDDED_LEVEL_ZERO\)/);
    assert.match(pins, /directory === adapter\.levelZero.*level-zero-static-complete\.patch/);
  });
  test("embedded SYCL uses the linked Level Zero allocator on both platforms", () => {
    const api = read_1("sycl/intel-uncompressed.inc");
    assert.match(api, /#if defined\(MOM_EMBEDDED_SYCL\)\s+api\.alloc = zeMemAllocDevice;\s+api\.free = zeMemFree;/);
    assertRows([ "scripts/build-native-gpu.js", "scripts/build-native-windows-gpu.js" ], (file) =>
      assert.match(read_1(file), /"-DMOM_EMBEDDED_SYCL"/, file));
    assert.doesNotMatch(read_1("scripts/dev.js"), /MOM_EMBEDDED_SYCL/);
  });
  test("the GPU-free loader fixture rejects an application-loader dependency", () => {
    const source = read_1("tests/reference/native-level-zero-static.cpp");
    assertMatches(source, [ /zeInit\(ZE_INIT_FLAG_GPU_ONLY\)/, /driverCalls != 1 \|\| loaderCalls/ ]);
    assert.match(cmake, /add_executable\(native-level-zero-driver/);
  });
  test("the real allocator proof wraps only CPU-backed driver ABI calls", () => {
    for (const name of [ "zeMemAllocHost", "zeMemGetAllocProperties", "zeMemFree" ]) { assert.ok(cmake.includes("--wrap=" + name)); }
    assert.match(cmake, /add_dependencies\(native-dpcpp-core native-umf-static native-level-zero-driver\)/);
  });
});

hostSuite("Static UMF Level Zero provider boundary", "mom-umf-static-", local => {
  const code = added(read_1("runtime/umf-static-level-zero.patch"));
  const body = code.match(/#ifdef UMF_STATIC_LEVEL_ZERO\n([\s\S]*?)#else/)?.[1] || "";
  test.before(() => {
    assert.ok(body, "Missing actual static provider binding");
    fs.writeFileSync(local("bindings.inc"), "static void init_ze_global_state(void) {\n" + body + "}\n");
    compilePrivateFixture(local(), "umf-static-level-zero.cpp", "bindings", cppWarnings);
  });
  sourceTests(code, [
    [ "archive entry binding remains opt-in for existing Engineering clients", /umf_option\(UMF_STATIC_LEVEL_ZERO [^\n]+ OFF\)/ ],
    [ "a shared library or disabled provider cannot request static binding",
      /UMF_STATIC_LEVEL_ZERO AND \(UMF_BUILD_SHARED_LIBRARY OR NOT UMF_BUILD_LEVEL_ZERO_PROVIDER\)/ ],
    [ "the selected policy reaches the actual provider translation unit", /target_compile_definitions\(umf PRIVATE UMF_STATIC_LEVEL_ZERO=1\)/ ],
  ]);
  test("all required and previously optional entrypoints bind without loader/environment probes", () => {
    const fields = [ ...body.matchAll(/g_ze_ops\.(\w+) = (\w+);/g) ];
    assert.equal(fields.length, 13); assert.equal(new Set(fields.map(field => field[1])).size, 13);
    for (const field of fields) { assert.equal(field[1], field[2]); }
    assert.doesNotMatch(body, /utils_open_library|utils_get_symbol_addr|getenv\(/);
  });
  for (const override of [ "", "/unavailable/loader.so", "libze_loader.so.1", "/tmp/hostile-provider.dll" ]) {
    test(`actual binding ignores loader override ${override || "(empty)"}`, () =>
      expectRun(local("bindings"), [], { timeout: 5000, stdout: /13 exact callbacks/,
        env: { ...process.env, UMF_ZE_LOADER_LIB_NAME: override }}));
  }
});

hostSuite("Native compiler ELF namespace isolation", "mom-compiler-isolation-", local => {
  const { isolateCompilerObject, groupSignatures } = require("../scripts/native-compiler-isolation");
  let receipt;
  const cxx = process.env["CXX"] || "c++";
  function capture(command, args) {
    return expectRun(command, args, { timeout: 30000, env: { ...process.env, LC_ALL: "C" }}).stdout;
  }
  function isolate(input, directory, entryPoints = [ "isolated_compiler" ]) {
    return isolateCompilerObject(input, local(directory), { prefix: "mom_test_", entryPoints });
  }
  function definedGlobals(object) {
    const symbols = capture("nm", [ "-P", "-g", "--defined-only", object ]);
    return symbols.trim().split("\n").map(line => line.split(/\s+/)[0] || "");
  }
  test.before(() => {
    const fixture = path.join(__dirname, "native/compiler-isolation.cpp");
    for (const [ mode, value ] of [[ "host", 41 ], [ "library", 17 ]]) {
      capture(cxx, [ "-std=c++17", "-O0", "-ffunction-sections", "-fdata-sections", `-DMOM_COMPILER_VALUE=${value}`,
        ...(mode === "host" ? [ "-DMOM_COMPILER_HOST" ] : []), "-c", fixture, "-o", local(mode + ".o") ]);
    }
    receipt = isolate(local("library.o"), "isolated");
  });
  test("keeps only the original C bridge externally unprefixed", () => {
    assert.deepEqual(receipt.entryPoints, [ "isolated_compiler" ]);
    const names = definedGlobals(receipt.object);
    assert.ok(names.includes("isolated_compiler"));
    assert.ok(names.every((name) => name === "isolated_compiler" || name.startsWith("mom_test_")));
  });
  test("local constructor COMDAT signatures are renamed in addition to global definitions", () => {
    const signatures = groupSignatures(capture("readelf", [ "--wide", "--section-groups", receipt.object ]));
    assert.ok(signatures.length && signatures.every((name) => name.startsWith("mom_test_")));
    assert.ok(receipt.groups > 0 && receipt.renamed > receipt.definitions - 1);
  });
  test("both compiler versions retain independent constructor semantics in one executable", () => {
    capture(cxx, [ receipt.object, local("host.o"), "-Wl,--gc-sections", "-o", local("combined") ]);
    assert.match(capture(local("combined"), []), /Independent compiler constructors/);
  });
  test("the old globals-only isolation fails the same two-version control", () => {
    const map = definedGlobals(local("library.o"))
      .filter((name) => name !== "isolated_compiler").map((name) => `${name} mom_old_${name}`).join("\n") + "\n";
    fs.writeFileSync(local("old.map"), map);
    capture("objcopy", [ "--redefine-syms=" + local("old.map"), local("library.o"), local("old.o") ]);
    const link = spawnSync(cxx, [ local("old.o"), local("host.o"), "-o", local("old") ], { encoding: "utf8", timeout: 30000 });
    if (link.status === 0) {
      assert.notEqual(spawnSync(local("old"), [], { encoding: "utf8", timeout: 5000 }).status, 0);
    } else { assert.match(link.stderr, /undefined reference|undefined symbol|discarded section/); }
  });
  test("preserves the original compiler object byte-for-byte", () => {
    assert.equal(sha256(fs.readFileSync(local("library.o"))), receipt.inputSha256);
  });
  const library = () => local("library.o");
  testCases([
    [ "cannot overwrite an earlier isolation receipt", library, "isolated", /EEXIST/ ],
    [ "requires the declared bridge to be defined by this graph", library, "missing", /Missing compiler C bridge/, [ "missing_entry" ]],
    [ "rejects non-relocatable executables before objcopy", () => "/bin/true", "executable", /relocatable/ ],
    [ "cannot accidentally prefix an already isolated graph twice", () => receipt.object, "twice", /already isolated/ ],
  ], (_t, getInput, directory, error, entries) => {
    const input = getInput();
    assert.throws(() => isolate(input, directory, entries), error);
  });
  test("rejects relative paths and malformed or duplicated bridge names", () => {
    const input = local("library.o"), output = local("invalid");
    for (const options of [{ prefix: "bad prefix_", entryPoints: [ "isolated_compiler" ]},
      { prefix: "mom_test_", entryPoints: [ "isolated_compiler", "isolated_compiler" ]},
      { prefix: "mom_test_", entryPoints: []}, { prefix: "mom_test_", entryPoints: [ "bad name" ]}]) {
      assert.throws(() => isolateCompilerObject(input, output, options), /unique C entries/);
    }
    assert.throws(() => isolate("relative.o", "invalid"), /absolute paths/);
    assert.equal(fs.existsSync(local("invalid")), false);
  });
  test("incomplete compiler graphs cannot leave unresolved LLVM entries", () => {
    const input = local("incomplete.o");
    capture(cxx, [ "-std=c++17", "-O0", "-DMOM_COMPILER_VALUE=17", "-DMOM_COMPILER_INCOMPLETE", "-c",
      path.join(__dirname, "native/compiler-isolation.cpp"), "-o", input ]);
    assert.throws(() => isolate(input, "incomplete"), /not self-contained/);
  });
  test("group parsing rejects unsupported or malformed selection keys", () => {
    assert.deepEqual(groupSignatures("There are no section groups in this file."), []);
    assert.throws(() => groupSignatures("group section [1] unknown\n"), /Unsupported ELF/);
    assert.throws(() => groupSignatures("COMDAT group section [1] `.group' [bad key] contains 1 sections:\n"), /Unsupported ELF/);
  });
});

hostSuite("Static DPC++ complete-artifact receipts", "mom-dpcpp-receipts-", local => {
  const pins = require("../scripts/native-dpcpp-pins");
  // Fixtures come from the host toolchain, not the release sysroot, so audit them against the host's own glibc.
  const hostGlibc = process.report.getReport().header.glibcVersionRuntime;
  const auditBuild = (output, profile) =>
    pins.auditBuild(output, profile === "level_zero", profile === "cuda", profile === "opencl", hostGlibc);
  let serial = 0;
  test.before(() => {
    const programs = [
      [ "clean", "int main(){return 0;}", [ "-static-libstdc++", "-static-libgcc" ]],
      [ "node", "namespace node {void forbidden(){}} int main(){node::forbidden();}", [ "-static-libstdc++", "-static-libgcc" ]],
      [ "shared", '#include <iostream>\nint main(){std::cout << "fixture";}', []],
    ];
    for (const [ name, source, flags ] of programs) {
      expectRun(process.env["CXX"] || "c++", [ "-x", "c++", "-", ...flags, "-o", local(name) ],
        { input: source, timeout: 30000 });
    }
  });
  function fixture() {
    const directory = local(String(++serial)); fs.mkdirSync(directory);
    for (const name of [ "native-dpcpp-core", "native-static-adapter-selection", "native-umf-static", "native-level-zero-driver", "native-opencl-binding-static", "native-opencl-binding-dynamic", "native-opencl-driver" ]) {
      fs.copyFileSync(local("clean"), path.join(directory, name));
    }
    return directory;
  }
  const core = "native-dpcpp-core", selection = "native-static-adapter-selection", allocator = "native-umf-static";
  function receipt(name, profile, expected, ...files) {
    test(name, () => {
      const { artifacts, sources } = auditBuild(fixture(), profile);
      if (Array.isArray(expected)) {
        assert.deepEqual(artifacts.map(entry => path.basename(entry.executable)), expected);
      } else { assert.equal(artifacts.length, expected); }
      for (const file of files) { assert.match(sources[file] || "", /^[a-f0-9]{64}$/, file); }
    });
  }
  receipt("the core-only proof records the static runtime inputs without adapter artifacts", "core", [ core ],
    "tests/native/dpcpp-static/CMakeLists.txt", "tests/reference/native-dpcpp-static.cpp", "runtime/driver-library.cpp");
  receipt("Level Zero audits the core, selection, allocator and full-loader boundary", "level_zero", 4);
  receipt("OpenCL audits both binding controls and the original ICD loader spy", "opencl", 5,
    "runtime/dpcpp-static-opencl.patch", "tests/reference/native-opencl-binding.cpp", "tests/native/driver-library.cpp");

  function rejectArtifact(name, profile, replacement, ...files) {
    const errors = { missing: /Input query failed/, node: /Node\/V8\/N-API/, shared: /application dependency/ };
    testRows(name, () => files, (file) => {
      const directory = fixture(), target = path.join(directory, file);
      if (replacement === "missing") { fs.unlinkSync(target); } else { fs.copyFileSync(local(replacement), target); }
      assert.throws(() => auditBuild(directory, profile), errors[replacement], file);
    });
  }
  rejectArtifact("an absent OpenCL loader spy fails closed", "opencl", "missing", "native-opencl-driver");
  test("static adapter selection evidence is mandatory for every adapter profile", () => {
    const directory = fixture();
    fs.unlinkSync(path.join(directory, selection));
    assertThrowsEach(profile => auditBuild(directory, profile), [ "level_zero", "cuda", "opencl" ], /Input query failed/);
  });
  rejectArtifact("a forbidden runtime cannot hide in either OpenCL binding control", "opencl", "node",
    "native-opencl-binding-static", "native-opencl-binding-dynamic");
  rejectArtifact("an OpenCL loader spy cannot depend on application shared libraries", "opencl", "shared", "native-opencl-driver");
  testRows("receipts include complete binary hashes, sizes and OS dependencies", () => auditBuild(fixture(), "level_zero").artifacts,
    (artifact) => {
      assert.match(artifact.sha256, /^[a-f0-9]{64}$/); assert.equal(artifact.bytes, fs.statSync(artifact.executable).size);
      assert.ok(artifact.needed.includes("libc.so.6"));
    });
  receipt("provider patch and real allocation fixture are recorded with their inputs", "level_zero", 4,
    "runtime/umf-static-level-zero.patch", "tests/reference/native-umf-static.cpp",
    "runtime/level-zero-static-complete.patch", "tests/reference/native-level-zero-static.cpp");
  receipt("CUDA receipts retain isolation, forwarding and dispatch-factory sources", "cuda", [ core, selection ],
    "runtime/dpcpp-static-adapters.patch", "runtime/system-driver.h", "scripts/native-cuda-adapter.js",
    "scripts/native-compiler-isolation.js", "tests/native/dpcpp-static/cuda-factory.cpp");
  test("incremental audits preserve their predecessors", () => {
    const directory = fixture(), first = auditBuild(directory, "level_zero"), second = auditBuild(directory, "level_zero");
    assert.notEqual(first.audit, second.audit);
    assert.deepEqual(readJson(path.join(first.audit, "result.json")), first);
  });
  rejectArtifact("a forbidden runtime in the secondary allocator cannot hide behind a clean core", "level_zero", "node", allocator);
  rejectArtifact("an absent secondary artifact fails closed", "level_zero", "missing", allocator);
  rejectArtifact("a secondary application shared dependency fails closed", "level_zero", "shared", allocator);
  test("malformed executable data is not treated as an empty dependency list", () => {
    const directory = fixture(); fs.writeFileSync(path.join(directory, "native-dpcpp-core"), "not ELF");
    assert.throws(() => auditBuild(directory, "core"), /Input query failed/);
  });
  test("symbol and dependency evidence is retained for each artifact", () => {
    const { audit } = auditBuild(fixture(), "level_zero");
    for (const name of [ "native-dpcpp-core", "native-umf-static" ]) {
      assert.match(fs.readFileSync(path.join(audit, name + ".dependencies.log"), "utf8"), /NEEDED/);
      assert.match(fs.readFileSync(path.join(audit, name + ".symbols.log"), "utf8"), /\bmain\b/);
    }
  });
});

hostSuite("Unused CUDA cleanup isolation", "mom-cuda-cleanup-", local => {
  test.before(() => {
    fs.writeFileSync(local("release.inc"),
      extractCppBlock(read_1("sycl/pearlhash/cuda-search.inc"), "  void release() noexcept"));
    compilePrivateFixture(local(), "cuda-unused-cleanup.cpp", "cleanup", []);
  });
  const execute = mode => expectRun(local("cleanup"), [ String(mode) ], { timeout: 5000 });
  for (const [ mode, label ] of [ "unused", "module only", "completion event only", "context only", "retained primary only", "start event only", "all resources" ].entries()) {
    test(`${label}: no foreign-driver probe and idempotent release`, () => { execute(mode); });
  }
});

test.describe("Native AdaptiveCpp GPU source profiles", () => {
  const { gpuProfile } = require("../scripts/native-gpu-build");
  for (const backend of [ "cuda", "hip", "cuda-hip" ]) {
    test(`${backend} enables exactly its declared NVRTC and HIPRTC APIs`, () => {
      const profile = gpuProfile(backend);
      assert.equal(profile.cuda, backend !== "hip"); assert.equal(profile.hip, backend !== "cuda");
      assert.equal(profile.definitions.includes("-DMOM_STATIC_NVRTC"), profile.cuda);
      assert.equal(profile.definitions.includes("-DMOM_SYCL_ADAPTIVECPP_CUDA"), profile.cuda);
      assert.equal(profile.definitions.includes("-DMOM_STATIC_HIPRTC"), profile.hip);
      assert.equal(profile.definitions.includes("-DMOM_SYCL_HAS_HIP"), profile.hip);
      // Octopus's native route: AMD WMMA on HIP, SM 7.x WMMA through SSCP inline PTX on CUDA.
      assert.ok(profile.definitions.includes("-DMOM_OCTOPUS_HAS_SYCL_NATIVE"));
      // The int8 CUDA tensor code (SM 8.0+) still belongs to the DPC++ lane; linking CUDA runtime
      // support alone must not advertise that implementation in an SSCP translation unit.
      assert.ok(!profile.definitions.includes("-DMOM_SYCL_HAS_CUDA"));
      assert.equal(new Set(profile.definitions).size, profile.definitions.length);
    });
  }
  test("unreviewed or ambiguous profiles fail before SDK lookup or output creation", () => {
    assertThrowsEach(gpuProfile, [ "", "auto", "hip-cuda", "cuda-hip-hip", "cuda,hip", "cuda-hip ", "cuda-hip-opencl" ],
      /explicit cuda, hip or cuda-hip/);
    if (process.platform !== "linux") { return; } // The executable producer is Linux-only.
    checkBuildGate("native-gpu-build.js", [ "/unavailable/source", "/unavailable/build", "/unavailable/output" ],
      { MOM_AOT_SYCL_BACKEND: "auto" }, /explicit cuda, hip or cuda-hip/, /ENOENT|spawn|mkdir/);
  });
});

test.describe("Native GPU Core build boundary", () => {
  const { syclSources } = require("../scripts/native-gpu-build");
  const gyp = read_1("binding.gyp");
  test("the native build reads the maintained complete base source list", () => {
    const sources = syclSources(gyp);
    assert.equal(sources.length, 22);
    assertIncludes(sources, [ "sycl/lib.cpp", "sycl/pearlhash/pearlhash.cpp", "sycl/cn-gpu/cn-gpu.cpp",
      "sycl/kawpow/kawpow.cpp", "sycl/c29/c29.cpp", "sycl/c30/c30.cpp" ]);
  });
  test("binding.gyp is read as data: comment lines are skipped, gyp expressions fail closed", () => {
    assert.equal(syclSources(`# comment\n${gyp}`).length, 22);
    assert.throws(() => syclSources(`arbitrary Python input\n${gyp}`), /Unrecognized/);
  });
  const sycl = { target_name: "sycl", sources: syclSources(gyp) };
  const replaceSource = file => gyp.replace('"sycl/lib.cpp"', JSON.stringify(file));
  rejectCases(syclSources, /Unrecognized/, [
    [ "missing or ambiguous target registries fail closed", "{}", JSON.stringify({ targets: [ sycl, sycl ]}) ],
    [ "an incomplete source list is not replaced by algorithm stubs",
      JSON.stringify({ targets: [{ target_name: "sycl", sources: [ "sycl/lib.cpp" ]}]}) ],
    [ "source paths cannot escape the maintained SYCL directory",
      ...[ "../sycl/lib.cpp", "sycl/../../lib.cpp", "/tmp/lib.cpp", "sycl/lib.cpp;bad" ].map(replaceSource) ],
    [ "duplicate sources cannot silently introduce duplicate registrations", gyp.replace('"sycl/lib.cpp"', '"sycl/lib.cpp", "sycl/lib.cpp"') ],
  ]);
  const application = read_1("scripts/build-native-application.js"), services = read_1("runtime/services.cpp");
  sourceTests(application, [
    [ "controller integration requires explicit build-only admission and stub-free provenance", [
      /process\.env\["MOM_AOT_BUILD_ONLY"\] !== "1"\) \{\s*throw new Error\("Application build requires/,
      /provenance\.gpu !== true/, /file\.includes\("gpu-unavailable"\)/ ]],
    [ "the native policy embeds the maintained Markdown, not a parallel configuration table",
      [ /fs\.readFileSync\(path\.join\(repo, "GPU-CONFIG\.md"\)\)/, /nativeResources\(\[\{\s*name: "GPU-CONFIG\.md", data: policy\s*\}\]\)/ ]],
  ]);
  test("native mode retires SYCL state after draining Core workers", () => {
    const host = read_1("runtime/host.cpp");
    assert.match(host, /release_console_bindings\(SHConsoleContext\s*\*\s*context\)\s*\{\s*mom::runtime::closeLoop\(context\);[\s\S]*?sycl_cleanup\(\);/);
  });
  const build = read_1("scripts/native-gpu-build.js");
  sourceTests(build, [
    [ "the complete graph and primitive use the same reviewed runtime configuration",
      [ /require\("\.\/native-sycl-inputs"\)/, /staticSyclInputs\(source, build, output, backend\)/ ],
      /spawnSync\([^\n]*(?:docker|nvidia-smi)|-lgomp|-lcudart\b/ ],
    [ "NVRTC retains matching static CUDA compiler components",
      [ /\[\s*"nvrtc_static", "nvrtc-builtins_static", "nvptxcompiler_static"\s*\]/, /inputs\.libraries\.push\(file\)/ ]],
  ]);
  test("every native GPU translation unit uses the same compiler API definition", () => {
    const common = build.slice(build.indexOf("const compileFlags"), build.indexOf("function compile("));
    assert.match(common, /\.\.\.definitions/);
    assert.equal((build.match(/"-DMOM_STATIC_NVRTC"/g) || []).length, 1);
  });
  test("static NVIDIA compiler links retain legacy constructor execution", {
    skip: process.platform !== "linux" ? "ELF linker policy" : false,
  }, (t) => {
    const linker = fs.existsSync("/usr/lib/llvm-21/bin/ld.lld") ? "/usr/lib/llvm-21/bin/ld.lld" : "ld.lld";
    const available = spawnSync(linker, [ "--version" ], { encoding: "utf8" });
    if (available.error) { t.skip("LLD is not installed"); return; }
    assert.equal(available.status, 0, available.stderr);
    const temporary = plainTempDir(t, "mom-legacy-ctors-");
    const executable = path.join(temporary, "constructors");
    const source = path.join(__dirname, "native/static-constructors.cpp");
    for (const fixed of [ false, true ]) {
      expectRun("c++", [ "-std=c++17", "-O2", ...(path.isAbsolute(linker) ? [ "-B", path.dirname(linker) ] : []),
        "-fuse-ld=lld", "-Wl,--gc-sections",
        ...(fixed ? [ "-Wl,-T," + path.join(__dirname, "../runtime/static-constructors.ld") ] : []),
        source, "-o", executable ], { timeout: 30000 });
      const result = spawnSync(executable, [], { encoding: "utf8", timeout: 5000 });
      // Some newer linkers may already handle .ctors; always require fixed behavior, while
      // recording the observed baseline rather than asserting that every tool must be broken.
      if (fixed) { assert.equal(result.status, 0, result.error?.message || result.stderr); } else { assert.ok(result.status === 0 || result.status === 1, result.stderr); }
    }
    assert.match(build, /inputs\.links\.push\("-Wl,-T," \+ path\.join\(repo, "runtime\/static-constructors\.ld"\)\)/);
  });
  test("only the exact built-in policy path bypasses filesystem reads", () => {
    assert.match(services, /if \(path == kEmbeddedPolicyPath\) \{\s*const auto bytes = embedded_resource\("GPU-CONFIG\.md"\)/);
    assert.doesNotMatch(services, /(?:basename|ends_with)\([^\n]*GPU-CONFIG/);
  });
  test("embedded defaults remain optional outside the native controller build", () => {
    assert.match(services, /#ifdef MOM_EMBEDDED_APP_RESOURCES\s*#include "app-resources\.inc"\s*#endif/);
    assert.match(application, /name === "services" \?\s*\[\s*"-DMOM_EMBEDDED_APP_RESOURCES"/);
  });
  test("PearlHash NVRTC binds the selected nonzero device in both compiler families", {
    skip: process.platform === "win32" ? "requires a host C++ compiler" : false,
  }, t => {
    const temporary = plainTempDir(t, "mom-native-ordinal-");
    const method = read_1("sycl/pearlhash/cuda-search.inc")
      .match(/static CUdevice native_device\(const sycl::device& device\) \{[\s\S]*?#endif\s*\}/)?.[0];
    assert.ok(method, "production method not found");
    fs.writeFileSync(path.join(temporary, "selection.inc"), `struct PearlSelection {${method}};`);
    for (const flags of [[], [ "-DMOM_SYCL_ADAPTIVECPP" ]]) {
      const executable = compilePrivateFixture(temporary, "cuda-selected-device.cpp", "selection",
        [ ...cppWarnings, ...flags ], "c++");
      expectRun(executable, [], { timeout: 5000, stdout: /Selected native CUDA ordinals/ });
    }
  });
});
