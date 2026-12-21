"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const nodeTls = require("node:tls");
const { TLSSocket, connect } = require("../runtime/tls");
const fs = require("node:fs"), path = require("node:path");
const { spawnSync } = require("node:child_process");
const { extractCppBlock } = require("./common/cpp-source");
const { tempDir } = require("./common/temp-dir");
const compiler = process.env["CXX"] || "c++";

test.describe("Native certificate verification diagnostics", { skip: process.platform !== "linux" }, () => {
  test("production error mapping retains certificate failures and rejects unknown errors generically", (t) => {
    const directory = tempDir(t, "mom-tls-errors-");
    const source = fs.readFileSync(path.join(__dirname, "../runtime/tls.cpp"), "utf8");
    const names = [ "INVALID_PURPOSE", "INVALID_CA", "CERT_REVOKED", "CERT_REJECTED", "CERT_UNTRUSTED",
      "CERT_SIGNATURE_FAILURE", "UNABLE_TO_GET_ISSUER_CERT", "PATH_LENGTH_EXCEEDED", "CERT_CHAIN_TOO_LONG",
      "CERT_HAS_EXPIRED", "CERT_NOT_YET_VALID", "DEPTH_ZERO_SELF_SIGNED_CERT", "SELF_SIGNED_CERT_IN_CHAIN" ];
    const file = path.join(directory, "errors.cpp"), executable = path.join(directory, "errors");
    fs.writeFileSync(file, "#include <openssl/x509_vfy.h>\n#include <cassert>\n#include <cstring>\n" +
      extractCppBlock(source, "const char *verificationCode(") + "int main(){\n" +
      names.map(name => `assert(std::strcmp(verificationCode(X509_V_ERR_${name}),"${name}")==0);`).join("\n") +
      '\nassert(std::strcmp(verificationCode(X509_V_OK),"")==0);\n' +
      'assert(std::strcmp(verificationCode(X509_V_ERR_HOSTNAME_MISMATCH),"ERR_TLS_CERT_ALTNAME_INVALID")==0);\n' +
      'assert(std::strcmp(verificationCode(X509_V_ERR_IP_ADDRESS_MISMATCH),"ERR_TLS_CERT_ALTNAME_INVALID")==0);\n' +
      'assert(std::strcmp(verificationCode(-1),"CERTIFICATE_VERIFY_FAILED")==0);\n}\n');
    /** @type {Array<[string, string[]]>} */
    const commands = [[ compiler, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", file, "-o", executable ]], [ executable, []]];
    for (const [ command, args ] of commands) {
      const result = spawnSync(command, args, { encoding: "utf8", timeout: 30000 });
      assert.equal(result.status, 0, result.error?.message || result.stderr);
    }
  });

  test("scoped IPv6 strips the zone only for IP SAN verification", (t) => {
    const directory = tempDir(t, "mom-tls-scoped-ip-");
    const source = fs.readFileSync(path.join(__dirname, "../runtime/tls.cpp"), "utf8");
    assert.match(source, /const auto ip = verificationIp\(hostname\);/);
    const loopbackCertificate = /** @type {import("node:tls").PeerCertificate} */ (/** @type {unknown} */ ({
      subjectaltname: "IP Address:0:0:0:0:0:0:0:1",
    }));
    const linkLocalCertificate = /** @type {import("node:tls").PeerCertificate} */ (/** @type {unknown} */ ({
      subjectaltname: "IP Address:fe80::1",
    }));
    const scopedIpv4Certificate = /** @type {import("node:tls").PeerCertificate} */ (/** @type {unknown} */ ({
      subjectaltname: "IP Address:127.0.0.1",
    }));
    assert.equal(nodeTls.checkServerIdentity("::1%lo", loopbackCertificate), undefined);
    assert.equal(nodeTls.checkServerIdentity("fe80::1%eth0", linkLocalCertificate), undefined);
    const scopedIpv4Error = nodeTls.checkServerIdentity("127.0.0.1%eth0", scopedIpv4Certificate);
    assert.ok(scopedIpv4Error);
    assert.equal(/** @type {Error & {code?: string}} */ (/** @type {unknown} */ (scopedIpv4Error)).code,
      "ERR_TLS_CERT_ALTNAME_INVALID");
    const file = path.join(directory, "scoped-ip.cpp"), executable = path.join(directory, "scoped-ip");
    fs.writeFileSync(file, [
      "#include <openssl/x509v3.h>", "#include <cassert>", "#include <cstring>", "#include <memory>", "#include <string>",
      extractCppBlock(source, "bool validIpv6Scope("),
      extractCppBlock(source, "std::unique_ptr<ASN1_OCTET_STRING, decltype(&ASN1_OCTET_STRING_free)> verificationIp("),
      "int main() {",
      "const unsigned char loopback[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1};",
      "const unsigned char linkLocal[16] = {0xfe,0x80,0,0,0,0,0,0,0,0,0,0,0,0,0,1};",
      "auto plain = verificationIp(\"::1\");",
      "assert(plain && ASN1_STRING_length(plain.get()) == 16 && std::memcmp(ASN1_STRING_get0_data(plain.get()), loopback, 16) == 0);",
      "auto scoped = verificationIp(\"::1%lo\");",
      "assert(scoped && ASN1_STRING_length(scoped.get()) == 16 && std::memcmp(ASN1_STRING_get0_data(scoped.get()), loopback, 16) == 0);",
      "auto namedScope = verificationIp(\"fe80::1%eth0\");",
      "assert(namedScope && ASN1_STRING_length(namedScope.get()) == 16 && std::memcmp(ASN1_STRING_get0_data(namedScope.get()), linkLocal, 16) == 0);",
      "auto extendedScope = verificationIp(\"::1%zone.with:chars\");",
      "assert(extendedScope && ASN1_STRING_length(extendedScope.get()) == 16);",
      "auto ipv4 = verificationIp(\"127.0.0.1\");",
      "assert(ipv4 && ASN1_STRING_length(ipv4.get()) == 4);",
      "assert(!verificationIp(\"127.0.0.1%eth0\"));",
      "assert(!verificationIp(\"pool.example\"));",
      "assert(!verificationIp(\"pool.example%eth0\"));",
      "assert(!verificationIp(\"::1%\"));",
      "assert(!verificationIp(\"::1%bad_zone\"));",
      "assert(!verificationIp(\"::1%lo%eth0\"));",
      "}", "",
    ].join("\n"));
    const result = spawnSync(compiler, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", file, "-lcrypto", "-o", executable ],
      { encoding: "utf8", timeout: 30000 });
    assert.equal(result.status, 0, result.error?.message || result.stderr);
    const run = spawnSync(executable, [], { encoding: "utf8", timeout: 30000 });
    assert.equal(run.status, 0, run.error?.message || run.stderr);
  });

  test("peer certificate fingerprint is Node-compatible uppercase SHA-256", (t) => {
    const directory = tempDir(t, "mom-tls-fingerprint-");
    const source = fs.readFileSync(path.join(__dirname, "../runtime/tls.cpp"), "utf8"),
      certificateFile = path.join(__dirname, "fixtures/tls-localhost-cert.pem"),
      expected = new (require("node:crypto").X509Certificate)(fs.readFileSync(certificateFile)).fingerprint256;
    const file = path.join(directory, "fingerprint.cpp"), executable = path.join(directory, "fingerprint");
    fs.writeFileSync(file, [
      "#include <openssl/err.h>", "#include <openssl/evp.h>", "#include <openssl/pem.h>", "#include <openssl/x509.h>",
      "#include <cassert>", "#include <string>",
      extractCppBlock(source, "std::string certificateFingerprint256(X509 *certificate)"),
      "int main(int argc, char **argv) {",
      "assert(argc == 2); BIO *input = BIO_new_file(argv[1], \"r\"); assert(input);",
      "X509 *certificate = PEM_read_bio_X509(input, nullptr, nullptr, nullptr); BIO_free(input); assert(certificate);",
      `assert(certificateFingerprint256(certificate) == "${expected}");`,
      "assert(certificateFingerprint256(nullptr).empty()); X509_free(certificate);",
      "}", "",
    ].join("\n"));
    const result = spawnSync(compiler, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", file, "-lcrypto", "-o", executable ],
      { encoding: "utf8", timeout: 30000 });
    assert.equal(result.status, 0, result.error?.message || result.stderr);
    const run = spawnSync(executable, [ certificateFile ], { encoding: "utf8", timeout: 30000 });
    assert.equal(run.status, 0, run.error?.message || run.stderr);
  });

  test("extra CA bundle loader handles UTF-8 paths on POSIX and mocked Windows libuv paths", (t) => {
    const directory = tempDir(t, "mom-tls-extra-ca-");
    const source = fs.readFileSync(path.join(__dirname, "../runtime/tls.cpp"), "utf8");
    const loader = extractCppBlock(source, "bool readExtraCaBundle(");
    const certPath = path.join(directory, "ca-é-💎.pem"), oversizedPath = path.join(directory, "large.pem"),
      missingPath = path.join(directory, "missing.pem");
    const certText = "-----BEGIN CERTIFICATE-----\nTEST\n-----END CERTIFICATE-----\n";
    fs.writeFileSync(certPath, certText);
    fs.writeFileSync(oversizedPath, Buffer.alloc(8 * 1024 * 1024 + 1, "x"));

    const posixCpp = path.join(directory, "extra-posix.cpp"), posixExe = path.join(directory, "extra-posix");
    fs.writeFileSync(posixCpp, [
      "#include <cassert>", "#include <cstdio>", "#include <cstdlib>", "#include <memory>",
      "#include <stdexcept>", "#include <string>",
      "struct TlsError : std::runtime_error { std::string code; TlsError(std::string c, std::string m) :",
      "  std::runtime_error(m), code(std::move(c)) {} };",
      loader,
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
    ].join("\n"));
    const buildPosix = spawnSync(compiler, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", posixCpp, "-o",
      posixExe ], { encoding: "utf8", timeout: 30000 });
    assert.equal(buildPosix.status, 0, buildPosix.error?.message || buildPosix.stderr);
    const runPosix = spawnSync(posixExe, [ certPath, missingPath, oversizedPath ], { encoding: "utf8", timeout: 30000 });
    assert.equal(runPosix.status, 0, runPosix.error?.message || runPosix.stderr);
    assert.match(runPosix.stderr, /Warning: cannot read NODE_EXTRA_CA_CERTS/);

    // Simulate the Windows libuv path cleanly on Linux to verify non-ACP UTF-8/WTF-8 handling and FD cleanup.
    const winDir = path.join(directory, "win"), winCpp = path.join(directory, "extra-win.cpp"),
      winExe = path.join(directory, "extra-win");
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
    fs.writeFileSync(winCpp, [
      "#include <cassert>", "#include <cstdio>", "#include <memory>", "#include <stdexcept>", "#include <string>",
      "#include \"uv.h\"",
      "struct TlsError : std::runtime_error { std::string code; TlsError(std::string c, std::string m) :",
      "  std::runtime_error(m), code(std::move(c)) {} };",
      loader,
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
    ].join("\n"));
    const buildWin = spawnSync(compiler, [ "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-D_WIN32",
      "-I", winDir, winCpp, "-o", winExe ], { encoding: "utf8", timeout: 30000 });
    assert.equal(buildWin.status, 0, buildWin.error?.message || buildWin.stderr);
    const runWin = spawnSync(winExe, [], { encoding: "utf8", timeout: 30000 });
    assert.equal(runWin.status, 0, runWin.error?.message || runWin.stderr);
  });
});

test.describe("Native TLS adapter", { concurrency: false }, () => {
  /** @type {(event: string, value?: unknown) => void} */
  let dispatch;
  /** @type {unknown[]} */
  let configuration;
  /** @type {string[]} */
  let writes;
  /** @type {number[]} */
  let closes;
  /** @type {number[]} */
  let endings;
  /** @type {Record<string, unknown>} */
  const saved = {};
  const names = [ "__momTCPConnect", "__momTCPWrite", "__momTLSConfigure", "__momHandleClose", "__momTCPEnd" ];
  test.beforeEach(() => {
    names.forEach((name) => { saved[name] = Reflect.get(globalThis, name); });
    configuration = []; writes = []; closes = []; endings = [];
    globalThis.__momTCPConnect = (_host, _port, callback) => { dispatch = callback; return 9; };
    globalThis.__momTLSConfigure = (...args) => { configuration = args; };
    globalThis.__momTCPWrite = (_id, data) => { writes.push(Buffer.from(data).toString()); return true; };
    globalThis.__momHandleClose = (id) => { closes.push(id); };
    globalThis.__momTCPEnd = (id) => { endings.push(id); };
  });
  test.afterEach(() => {
    names.forEach((name) => {
      if (saved[name] === undefined) { Reflect.deleteProperty(globalThis, name); } else { Reflect.set(globalThis, name, saved[name]); }
    });
  });
  function socket() { return new TLSSocket({ host: "127.0.0.1", port: 1234 }); }

  function secure(authorized = true, authorizationError = "", fingerprint256 = "") {
    dispatch("secureConnect", { authorized, authorizationError, fingerprint256 });
  }

  test("default certificate verification is enabled without implicit SNI", () => {
    socket(); assert.deepEqual(configuration, [ 9, "127.0.0.1", "", true, null ]);
  });
  test("verification can only be disabled explicitly", () => {
    const client = new TLSSocket({ host: "127.0.0.1", port: 1234, rejectUnauthorized: false });
    assert.equal(client.encrypted, true);
    assert.equal(configuration[3], false);
  });
  test("explicit servername controls both SNI and verified peer identity", () => {
    const client = new TLSSocket({ host: "127.0.0.1", port: 1234, servername: "pool.example" });
    assert.equal(client.encrypted, true);
    assert.deepEqual(configuration.slice(1, 3), [ "pool.example", "pool.example" ]);
  });
  test("custom CA text and Buffer arrays preserve PEM contents", () => {
    const client = new TLSSocket({ host: "127.0.0.1", port: 1234, ca: [ "first", Buffer.from("second") ]});
    assert.equal(client.encrypted, true);
    assert.equal(configuration[4], "first\nsecond");
  });
  test("typed-array and DataView CAs preserve their exact byte ranges", () => {
    const first = Uint8Array.from([ 120, 102, 105, 114, 115, 116, 121 ]);
    const typed = new Uint8Array(first.buffer, 1, 5);
    const firstClient = new TLSSocket({ host: "127.0.0.1", port: 1234, ca: typed });
    assert.equal(firstClient.encrypted, true);
    assert.equal(configuration[4], "first");
    const second = Uint8Array.from([ 120, 115, 101, 99, 111, 110, 100, 121 ]);
    const view = new DataView(second.buffer, 1, 6);
    const secondClient = new TLSSocket({ host: "127.0.0.1", port: 1234, ca: view });
    assert.equal(secondClient.encrypted, true);
    assert.equal(configuration[4], "second");
  });
  test("invalid CA types fail and release the pending TCP handle", () => {
    assert.throws(() => new TLSSocket({ host: "127.0.0.1", port: 1234,
      ca: /** @type {string} */ (/** @type {unknown} */ (42)) }), TypeError);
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
  test("tracks readable and writable state across end/destroy and rejects closed writes before parsing bytes", async () => {
    const client = socket();
    assert.equal(client.readable, true); assert.equal(client.writable, true);
    dispatch("end");
    assert.equal(client.readable, false); assert.equal(client.writable, false);
    /** @type {Error | undefined} */
    let callbackError, emittedError;
    client.on("error", (error) => { emittedError = error; });
    const bad = /** @type {string} */ (/** @type {unknown} */ (123));
    assert.equal(client.write(bad, (error) => { callbackError = error; }), false);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(/** @type {NodeJS.ErrnoException | undefined} */ (callbackError)?.code, "ERR_STREAM_WRITE_AFTER_END");
    assert.equal(emittedError, callbackError);
    assert.deepEqual(writes, []);
    const destroyed = socket().destroy();
    assert.equal(destroyed.readable, false); assert.equal(destroyed.writable, false);
    /** @type {Error | undefined} */
    let destroyedError;
    assert.equal(destroyed.write(bad, (error) => { destroyedError = error; }), false);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(/** @type {NodeJS.ErrnoException | undefined} */ (destroyedError)?.code, "ERR_STREAM_DESTROYED");
  });
});
