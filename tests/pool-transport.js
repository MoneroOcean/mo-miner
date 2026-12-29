"use strict";

const { test, testCases, assert, fs, path } = require("./common/host-test");
const { X509Certificate } = require("node:crypto");
const events = require("node:events");
const net = require("node:net");
const tls = require("node:tls");

const pool = require("../pool");
const { mockPoolOptions, clearPoolTimers } = require("./logic/support");

const tlsFixture = path.join(__dirname, "fixtures");
const tlsCertificate = fs.readFileSync(path.join(tlsFixture, "tls-localhost-cert.pem"), "utf8");
const tlsPrivateKey = fs.readFileSync(path.join(tlsFixture, "tls-localhost-key.pem"), "utf8");
const tlsFingerprint = new X509Certificate(tlsCertificate).fingerprint256;
const tlsFingerprintPlain = tlsFingerprint.replaceAll(":", "");
// None of these fixture pools sends a job; keep the initial-job deadline out of every test.
const poolTime = { connect_throttle: 0, first_job_wait: 60 };

/**
 * Wait until `predicate` holds, re-checking whenever `emitter` emits `event`. The deadline only
 * reports a hang; it is far above any loaded-machine latency.
 */
function waitForEvent(emitter, event, predicate, message) {
  return new Promise((resolve, reject) => {
    const check = () => {
      if (!predicate()) { return; }
      clearTimeout(deadline);
      emitter.off(event, check);
      resolve();
    };
    const deadline = setTimeout(() => {
      emitter.off(event, check);
      reject(new assert.AssertionError({ message }));
    }, 30000);
    emitter.on(event, check);
    check();
  });
}

async function withPool(overrides, onSwitch, callback) {
  const previousOpt = globalThis.opt, previousSwitch = pool.switch_pool;
  const options = mockPoolOptions({ pool: { url: "127.0.0.1", ...overrides }, pool_time: poolTime });
  const poolConfig = options.pools[0];
  globalThis.opt = options;
  pool.switch_pool = onSwitch;
  try {
    pool.connect_pool_throttle(0, () => { throw new Error("Unexpected pool job"); });
    return await callback(poolConfig);
  } finally {
    // Disconnect callbacks before destroying the client, as clear_pool_connection does.
    const client = poolConfig.socket;
    poolConfig.socket = null;
    clearPoolTimers(poolConfig);
    client?.destroy?.();
    globalThis.opt = previousOpt;
    pool.switch_pool = previousSwitch;
  }
}

async function withLoopback(overrides, callback, reply) {
  const sockets = [], signals = new events.EventEmitter();
  let request = "", switches = 0;
  function accept(socket) {
    sockets.push(socket);
    socket.on("error", () => undefined);
    socket.on("data", chunk => {
      request += chunk.toString("utf8");
      reply?.(socket, request);
      signals.emit("data");
    });
  }
  const server = overrides.is_tls ? tls.createServer({ cert: tlsCertificate, key: tlsPrivateKey }, accept)
    : net.createServer(accept);
  server.on("tlsClientError", () => undefined);
  server.listen({ port: 0, host: "127.0.0.1" });
  await events.once(server, "listening");
  try {
    const address = server.address();
    assert.ok(address && typeof address === "object", "Loopback server has no address");
    const onSwitch = () => {
      if (!overrides.is_tls) { assert.fail("Unexpected pool failover"); }
      ++switches;
      signals.emit("switch");
    };
    return await withPool({ port: address.port, ...overrides }, onSwitch, poolConfig =>
      callback({ poolConfig, signals, request: () => request, switches: () => switches }));
  } finally {
    for (const socket of sockets) { socket.destroy(); }
    await new Promise(resolve => server.close(resolve));
  }
}

const tlsOptions = { is_tls: true, tls_verify: false };
const differentLeaf = tlsFingerprint.replace(/.$/, digit => digit === "0" ? "1" : "0");

function mixedCasePin() {
  const mixed = tlsFingerprint.replace(/[A-F]/, letter => letter.toLowerCase());
  assert.match(mixed, /[a-f].*[A-F]/);
  return mixed;
}

function wrongLastByte() {
  const wrong = differentLeaf.replaceAll(":", "");
  assert.notEqual(wrong, tlsFingerprintPlain);
  return wrong;
}

async function withMockTlsSocket(peerCertificate, callback) {
  const previousConnect = tls.connect;
  const writes = [];
  let switchCount = 0;
  const socket = Object.assign(new events.EventEmitter(), {
    write: (message) => { writes.push(message); return true; },
    destroy: () => undefined,
    getPeerCertificate: () => peerCertificate,
  });
  tls.connect = () => socket;
  try {
    const options = { ...tlsOptions, port: 1, tls_fingerprint: tlsFingerprintPlain };
    return await withPool(options, () => { ++switchCount; }, poolConfig =>
      callback({ socket, writes, switches: () => switchCount, poolConfig }));
  } finally {
    tls.connect = previousConnect;
  }
}

test.describe("Pool transport", { concurrency: false }, () => {
  test("real loopback pool transport handles fragmented newline-delimited jobs", async () => {
    function reply(socket, request) {
      if (!request.includes("\n")) { return; }
      const workerId = "worker-é";
      const response = Buffer.from(JSON.stringify({
        id: 1,
        jsonrpc: "2.0",
        error: null,
        result: { id: workerId },
      }) + "\n");
      const workerBytes = Buffer.from(workerId);
      const workerOffset = response.indexOf(workerBytes);
      const multibyteOffset = workerBytes.findIndex((byte) => byte > 0x7f);
      if (workerOffset < 0 || multibyteOffset < 0) {
        throw new Error("Loopback response has no multibyte worker id");
      }
      const splitAt = workerOffset + multibyteOffset + 1;
      socket.write(response.subarray(0, splitAt));
      setImmediate(() => socket.write(response.subarray(splitAt)));
    }
    await withLoopback({}, async ({ poolConfig, request }) => {
      const client = poolConfig.socket;
      assert.ok(client instanceof events.EventEmitter, "Pool test has no client socket");
      await waitForEvent(client, "data", () => poolConfig.logged_in, "Loopback pool login did not complete");
      assert.match(request(), /"method":"login"/);
      assert.equal(poolConfig["worker_id"], "worker-é");
    }, reply);
  });

  testCases([
    [ "self-signed loopback TLS remains accepted by default", null ],
    [ "matching unseparated leaf fingerprint sends login", () => tlsFingerprintPlain.toLowerCase() ],
    [ "matching colon-delimited uppercase leaf fingerprint sends login", () => tlsFingerprint ],
    [ "matching colon-delimited mixed-case leaf fingerprint sends login", mixedCasePin ],
  ], (t, pin) => withLoopback(pin ? { ...tlsOptions, tls_fingerprint: pin() } : tlsOptions, async ({ request, signals }) => {
    await waitForEvent(signals, "data", () => request().includes('"method":"login"'), t.name + ": missing login");
    assert.match(request(), /"method":"login"/);
  }));

  testCases([
    [ "wrong leaf fingerprint rejects before sending login", () => `00${tlsFingerprintPlain.slice(2)}` ],
    [ "a mismatch in the final fingerprint byte rejects before login", wrongLastByte ],
    [ "CA verification rejects the self-signed leaf even with its matching pin", () => tlsFingerprint, true ],
  ], (t, pin, tls_verify = false) => withLoopback({ ...tlsOptions, tls_verify, tls_fingerprint: pin() },
    async ({ request, switches, signals }) => {
      await waitForEvent(signals, "switch", () => switches() > 0, t.name + ": connection was not rejected");
      assert.equal(request(), "");
    }));

  test("TCP connect alone never sends credentials before secureConnect", async () => {
    await withMockTlsSocket({ fingerprint256: tlsFingerprint }, async ({ socket, writes }) => {
      socket.emit("connect");
      assert.deepEqual(writes, []);
      socket.emit("secureConnect");
      assert.equal(writes.length, 1);
      assert.match(writes[0] || "", /"method":"login"/);
    });
  });

  for (const [ kind, peer ] of [
    [ "missing", {}],
    [ "malformed", { fingerprint256: "not-a-fingerprint" }],
    [ "mismatched", { fingerprint256: differentLeaf }],
  ]) {
    test(`${kind} peer certificate fingerprint fails closed`, async () => {
      await withMockTlsSocket(peer, async ({ socket, writes, switches }) => {
        socket.emit("secureConnect");
        assert.ok(switches() > 0, `TLS accepted a ${kind} peer fingerprint`);
        assert.deepEqual(writes, []);
      });
    });
  }

  test("a stale TLS socket cannot send login after replacement", async () => {
    await withMockTlsSocket({ fingerprint256: tlsFingerprint }, async ({ socket, writes, poolConfig }) => {
      poolConfig.socket = { destroy: () => undefined };
      socket.emit("secureConnect");
      assert.deepEqual(writes, []);
    });
  });
});
