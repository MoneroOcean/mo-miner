"use strict";

const {
  test, describe, assert, fs, path, repo, assertMatches, directoryTest, expectRun, fixtureTest, tempDir, writeFile,
} = require("./common/host-test");
const { parseMemAvailableBytes, verifyNativeCiHostHeadroom, verifyNativeCiMemoryEnvelope } = require("../scripts/native-ci-memory-envelope");

function cgroupFixture(t) {
  const root = tempDir(t, "mom-native-ci-cgroup-"), directory = path.join(root, "system.slice", "run-build.scope");
  writeFile(path.join(directory, "memory.max"), "12884901888\n", { flag: "wx" });
  writeFile(path.join(directory, "memory.swap.max"), "0\n", { flag: "wx" });
  const verify = (record = "0::/system.slice/run-build.scope\n") => verifyNativeCiMemoryEnvelope(record, root);
  return { root, directory, verify };
}

describe("Native CI memory containment", () => {
  fixtureTest("admits only the exact 12 GiB, swap-zero cgroup-v2 envelope", cgroupFixture, ({ directory, verify }) => {
    assert.equal(verify(), directory);
    assert.throws(() => verify("2:memory:/legacy\n"), /unified cgroup-v2/);
    assert.throws(() => verify("0::/../outside\n"), /invalid unified cgroup path/);
    fs.writeFileSync(path.join(directory, "memory.max"), "max\n");
    assert.throws(verify, /memory.max envelope/);
  });

  fixtureTest("fails closed on missing or redirected cgroup controls", cgroupFixture, ({ root, directory, verify }) => {
    fs.unlinkSync(path.join(directory, "memory.swap.max"));
    assert.throws(verify, /memory.swap.max/);
    const outside = path.join(root, "outside");
    fs.mkdirSync(outside); fs.symlinkSync(outside, path.join(root, "linked"));
    assert.throws(() => verify("0::/linked\n"), /escaped the cgroup-v2 mount/);
  });

  test("requires strict host MemAvailable headroom before creating the producer scope", () => {
    const requiredBytes = 12 * 1024 ** 3 + 512 * 1024 ** 2,
      atLimit = `MemTotal: 16777216 kB\nMemAvailable: ${requiredBytes / 1024} kB\n`,
      aboveLimit = `MemTotal: 16777216 kB\nMemAvailable: ${requiredBytes / 1024 + 1} kB\n`;
    assert.equal(parseMemAvailableBytes(aboveLimit), requiredBytes + 1024);
    assert.throws(() => verifyNativeCiHostHeadroom(atLimit), /more than 12 GiB plus 512 MiB/);
    assert.deepEqual(verifyNativeCiHostHeadroom(aboveLimit), { availableBytes: requiredBytes + 1024, requiredBytes });
    assert.throws(() => parseMemAvailableBytes("MemAvailable: 10 kB\nMemAvailable: 11 kB\n"), /one MemAvailable/);
    assert.throws(() => parseMemAvailableBytes("MemAvailable: unlimited kB\n"), /malformed/);
    assert.throws(() => parseMemAvailableBytes("MemAvailable: 9007199254740992 kB\n"), /overflows/);
  });

  // Isolate shell transport from kernel admission, covered by the real verifier above.
  const nonRoot = { skip: process.platform !== "linux" || process.getuid?.() === 0 };
  function runChild(root, args, producer, env, success = "exit 0") {
    const verifier = writeFile(path.join(root, "verifier-node"),
      `#!/bin/sh\n[ -z "$NODE_OPTIONS$NODE_PATH" ] || exit 23\n${success}\n`, { mode: 0o700, flag: "wx" });
    const variables = { PATH: root + ":/usr/bin:/bin", ...producer };
    const input = Object.entries(variables).map(([ key, value ]) => key + "=" + value + "\0").join("");
    return expectRun("/bin/bash", [ path.join(repo, "scripts/run-bounded-native-ci.sh"),
      "--verify", String(process.getuid()), verifier, "--", ...args ], { env, input }).stdout;
  }

  directoryTest("restores multiline environment and literal argv only in the non-root child", "mom-ci-env-pipe-", nonRoot, (root) => {
    const stdout = runChild(root, [ process.execPath, "-e",
      "console.log(JSON.stringify({value:process.env.MOM_CI_ENV_FIXTURE,literal:process.env.CI_LITERAL,arg:process.argv[1],uid:process.getuid()}))",
      "literal $(not-a-command)" ], { MOM_CI_ENV_FIXTURE: "line1\nline2", CI_LITERAL: "$(not-a-command)" });
    assert.deepEqual(JSON.parse(stdout), { value: "line1\nline2", literal: "$(not-a-command)",
      arg: "literal $(not-a-command)", uid: process.getuid() });
  });

  directoryTest("producer PATH and Node preloads cannot replace the verifier", "mom-ci-verifier-env-", nonRoot, (root) => {
    writeFile(path.join(root, "node"), "#!/bin/sh\nprintf 'BYPASSED\\n'\nexit 0\n", { mode: 0o700, flag: "wx" });
    const stdout = runChild(root, [ "/usr/bin/env" ], { NODE_OPTIONS: "--require=/producer-only" },
      { ...process.env, NODE_OPTIONS: "--require=/missing-preload", NODE_PATH: root }, "printf 'verified\\n'");
    assertMatches(stdout, [ /^verified\n/, /NODE_OPTIONS=--require=\/producer-only/ ]);
    assert.doesNotMatch(stdout, /BYPASSED/);
  });
});
