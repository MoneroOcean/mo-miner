"use strict";

// SDK recipe identity: a script counts by its code and the pins it selects, not by its bytes.
const { test, assert, fs, path, repo, assertRows, readJson, tempDir, writeFiles } = require("./common/host-test");
const { sourceInputs } = require("../scripts/build-source-inputs");


/** Write files under a new root. */
function tree(t, files) {
  const root = tempDir(t, "mom-script-identity-");
  writeFiles(root, files);
  return root;
}

test.describe("Script identity", () => {
  test("a comment or layout edit changes no key; a code or literal edit does", t => {
    // eslint-disable-next-line no-template-curly-in-string -- the script text holds a template literal
    const base = 'const a = "x  y", b = `t ${ a } u`, c = /a  b/g; // note\nmodule.exports = { a, b, c };\n';
    const key = (text) => sourceInputs(tree(t, { "scripts/a.js": text }), [], [ "scripts/a.js" ]).graph["scripts/a.js"];
    const original = key(base);
    for (const same of [ base.replace("// note", "// other note"), "/* header\n */\n" + base.replace("const a =", "const  a  =\t"),
      base.replace("\n", "\n\n  // more\n\n") ]) { assert.equal(key(same), original, same); }
    for (const changed of [ base.replace("x  y", "x y"), base.replace("`t ", "`t  "), base.replace("a  b", "a b"),
      base.replace("{ a, b, c }", "{ a, b }"), base.replace("; // note\n", "\n") ]) { assert.notEqual(key(changed), original, changed); }
    // A slash after `)` starts a regular expression here: its spaces are code.
    assert.notEqual(key("if (a) /x  y/.test(b);\n"), key("if (a) /x y/.test(b);\n"));
  });

  test("a pin change changes only the scripts that select it", t => {
    const pins = { git: { x: { revision: "1" }, y: { revision: "2" }}, archives: { z: { sha256: "3" }},
      nvrtc: { "linux-12.6": { sha256: "4" }}};
    const scripts = { "scripts/a.js": 'const { selectPin } = require("./pins");\nmodule.exports = selectPin("git", "x");\n',
      "scripts/b.js": 'module.exports = require("./pins").selectPins("archives");\n', "scripts/c.js": "module.exports = 1;\n",
      // Any spelling of the import counts, and a pin name may hold hyphens and dots.
      "scripts/d.js": "const { selectPin } = require('./pins.js');\nmodule.exports = selectPin('nvrtc', 'linux-12.6');\n",
      "scripts/ci/e.js": 'module.exports = require("../pins").selectPin("git", "y");\n',
      "scripts/f.js": 'module.exports = \'require("./pins").selectPins("git")\';\n' };
    const keys = (table) =>
      sourceInputs(tree(t, { ...scripts, "scripts/pins.json": JSON.stringify(table) }), [], Object.keys(scripts)).graph;
    const original = keys(pins);
    const changed = (table) => Object.keys(original).filter(name => keys(table)[name] !== original[name]);
    assert.deepEqual(changed({ ...pins, git: { ...pins.git, x: { revision: "9" }}}), [ "scripts/a.js" ]);
    assert.deepEqual(changed({ ...pins, archives: { z: { sha256: "9" }}}), [ "scripts/b.js" ]);
    assert.deepEqual(changed({ ...pins, git: { ...pins.git, y: { revision: "9" }}}), [ "scripts/ci/e.js" ]);
    assert.deepEqual(changed({ ...pins, nvrtc: { "linux-12.6": { sha256: "9" }}}), [ "scripts/d.js" ]);
    // The message names the script with the platform's separator (scripts\a.js on Windows).
    assert.throws(() => keys({ git: {}, archives: {}, nvrtc: pins.nvrtc }), /Unknown pin selected by scripts[\\/]a\.js/);
  });

  test("pins are selected only by literal names", t => {
    for (const text of [ 'const { selectPin } = require("./pins"), name = "x";\nselectPin("git", name);\n',
      'const { selectPin } = require("./pins"), select = selectPin;\nselect("git", "x");\n',
      'const pins = require("./pins");\npins.selectPin("git", "x");\n', 'require("./pins").selectPin("git");\n',
      'require("./pins").selectPins("git", "x");\n', 'const { selectPin: pick } = require("./pins");\npick("git", "x");\n',
      'const { selectPin, other } = require("./pins");\nselectPin("git", "x");\n', 'const { selectPin } = require("./pins");\nselectPin(`git`, "x");\n' ]) {
      const root = tree(t, { "scripts/a.js": text, "scripts/pins.json": '{"git":{"x":{}}}' });
      assert.throws(() => sourceInputs(root, [], [ "scripts/a.js" ]), /Pins must be selected by literal names/, text);
    }
  });

  test("real recipes: each pin changes only its stages, a comment in a shared helper changes none", t => {
    const recipes = {
      llvm: [ ...require("../scripts/build-native-llvm-sdk").recipeFiles ],
      zstd: Object.keys(require("../scripts/build-native-zstd").zstdBuildRecipe().graph),
      openssl: Object.keys(require("../scripts/build-native-openssl").opensslBuildRecipe().graph),
      hermes: require("../scripts/build-native-hermes").hermesRecipeFiles("linux"),
    };
    const leaves = [ ...new Set(Object.values(recipes).flat()), "scripts/pins.json" ];
    const pins = readJson(path.join(repo, "scripts/pins.json"));
    const copy = (edits = {}) => tree(t, Object.fromEntries(leaves.map(name =>
      [ name, edits[name] ?? fs.readFileSync(path.join(repo, name), "utf8") ])));
    const keys = (root) => Object.fromEntries(Object.entries(recipes).map(([ name, files ]) =>
      [ name, JSON.stringify(sourceInputs(root, [], files.filter(file => file !== "scripts/pins.json"))) ]));
    const original = keys(copy());
    const changed = (edit) => {
      const table = structuredClone(pins); edit(table);
      const current = keys(copy({ "scripts/pins.json": JSON.stringify(table) }));
      return Object.keys(original).filter(name => current[name] !== original[name]).sort();
    };
    assertRows([ "zstd", "llvm", "openssl" ], (name) =>
      assert.deepEqual(changed(table => { table.archives[name].sha256 = "0".repeat(64); }), [ name ]));
    assert.deepEqual(changed(table => { table.git.hermes.revision = "0".repeat(40); }), [ "hermes" ]);
    assert.deepEqual(changed(table => { table.git.umf.revision = "0".repeat(40); }), []);
    const helper = "scripts/build-source-inputs.js", text = fs.readFileSync(path.join(repo, helper), "utf8");
    assert.deepEqual(keys(copy({ [helper]: "// A comment edit.\n" + text.replace("\n", "\n  /* and another */\n") })), original);
    assert.notDeepEqual(keys(copy({ [helper]: text + "\nvoid 0;\n" })), original);
  });
});
