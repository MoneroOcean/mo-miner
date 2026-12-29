"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { allowedUnreached, vendoredClosure } = require("../scripts/vendored-closure");
const { tempDir, writeFiles } = require("./common/fs-fixture");

test.describe("Vendored xmrig closure", () => {
  test("every vendored file except the licence texts is reachable and has no missing local includes", () => {
    const closure = vendoredClosure();
    assert.deepEqual(closure.unreached, allowedUnreached);
    assert.deepEqual(closure.missing, []);
  });

  test("includes are followed through every platform branch, file directory and include directory", (t) => {
    const root = tempDir(t, "mom-vendored-closure-");
    const files = {
      "binding.gyp": '# comment\n{ "targets": [ { "include_dirs": [ "xmrig" ], "sources": [ "native/core.cpp" ],\n' +
        '  "conditions": [ [ "OS==\'win\'", { "sources": [ "xmrig/asm/main.asm", "-DNOT_A_PATH" ] } ] ] } ] }',
      "native/core.cpp": '#include <stdint.h>\n#  include "crypto/hash.h"\n',
      "xmrig/crypto/hash.h": "#if 0\n#include \"impl.inc\"\n#endif\n",
      "xmrig/crypto/impl.inc": "",
      "xmrig/asm/main.asm": "\tinclude loop/body.inc\n",
      "xmrig/asm/loop/body.inc": "",
      "xmrig/crypto/unused.c": "",
    };
    writeFiles(root, files);
    assert.deepEqual(vendoredClosure(root), {
      reached: [ "xmrig/asm/loop/body.inc", "xmrig/asm/main.asm", "xmrig/crypto/hash.h", "xmrig/crypto/impl.inc" ],
      unreached: [ "xmrig/crypto/unused.c" ],
      missing: [],
    });
    fs.writeFileSync(path.join(root, "xmrig/crypto/impl.inc"), '#include "missing.h"\n');
    assert.deepEqual(vendoredClosure(root).missing, [ 'xmrig/crypto/impl.inc:1: #include "missing.h"' ]);
  });
});
