"use strict";

// Structural invariants for every workflow and local action; spelling is free to change.
const {
  test, describe, assert, fs, path, assertProperties, assertRows, testRows, testValue,
} = require("./common/host-test");
const { parse } = require("yaml");

const repo = path.resolve(__dirname, "..");
const workflowRoot = path.join(repo, ".github", "workflows");
const suffixExpression = /\$\{\{ env\.MOM_NATIVE_CI_SUFFIX \}\}/g;


function map(value) { return value && typeof value === "object" && !Array.isArray(value) ? value : {}; }
function list(value) { return Array.isArray(value) ? value : value === undefined || value === "" ? [] : [ value ]; }
function text(value) { return typeof value === "string" ? value : ""; }

function load(file) {
  // Actions interprets inputs after parsing YAML. Keep scalars such as "on" and "false" as text.
  return map(parse(fs.readFileSync(file, "utf8"), { schema: "failsafe" }));
}

const workflows = Object.fromEntries(fs.readdirSync(workflowRoot).filter(name => /\.ya?ml$/.test(name)).sort()
  .map(name => [ name, load(path.join(workflowRoot, name)) ]));
const actions = fs.readdirSync(path.join(repo, ".github", "actions")).map(name =>
  [ name, load(path.join(repo, ".github", "actions", name, "action.yml")) ]);

/** Every step in every job and local composite action. */
function allSteps() {
  const steps = Object.entries(workflows).flatMap(([ file, workflow ]) => Object.entries(map(workflow["jobs"]))
    .flatMap(([ job, value ]) => list(map(value)["steps"]).map(step => ({ where: file + ":" + job, step: map(step), job: map(value) }))));
  return [ ...steps, ...actions.flatMap(([ name, action ]) => list(map(action["runs"])["steps"]).map(step => ({ where: name, step: map(step), job: {}}))) ];
}

/** Substitute ${{ matrix.<key> }} with every value of the job's matrix. */
function matrixValues(value, job) {
  const match = /\$\{\{ matrix\.([A-Za-z0-9_-]+) \}\}/.exec(value);
  if (!match) { return [ value ]; }
  const matrix = map(map(job["strategy"])["matrix"]), key = match[1] || "",
    values = [ ...list(matrix[key]), ...list(matrix["include"]).map(row => map(row)[key]) ].map(text).filter(Boolean);
  return values.flatMap(item => matrixValues(value.replace(match[0], item), job));
}

/** Callers of the native job template with their inputs. */
function nativeCalls() {
  return Object.entries(workflows).flatMap(([ file, workflow ]) => Object.entries(map(workflow["jobs"]))
    .filter(([ , job ]) => text(map(job)["uses"]) === "./.github/workflows/native-job.yml")
    .map(([ id, job ]) => ({ where: file + ":" + id, with: map(map(job)["with"]) })));
}

function words(value) { return value.split(/\s+/).filter(Boolean); }

/** Artifact names produced anywhere, with "@" for the run suffix. */
function producedArtifacts() {
  const produced = new Set();
  for (const call of nativeCalls()) {
    for (const row of words(text(call.with["upload"]))) { produced.add(row.includes("=") ? row.split("=")[0] : path.posix.basename(row)); }
  }
  for (const { step, job } of allSteps().filter(row => text(row.step["uses"]).startsWith("actions/upload-artifact@"))) {
    const options = map(step["with"]), raw = text(options["archive"]) === "false";
    for (const value of matrixValues(text(raw ? options["path"] : options["name"]), job)) {
      const name = value.replace(suffixExpression, "@").replace(/\$\{\{ env\.NATIVE_NAME \}\}/g, "native-linux");
      if (name) { produced.add(raw ? path.posix.basename(name) : name); }
    }
  }
  return produced;
}

/** Expand "{a,b}" download patterns into names. */
function expand(pattern) {
  const match = /^(.*)\{([^{}]*)\}(.*)$/.exec(pattern);
  return match ? (match[2] || "").split(",").flatMap(item => expand((match[1] || "") + item + (match[3] || ""))) : [ pattern ];
}

/** Concrete artifact names (or name templates) for a download step. */
function downloadedNames(name, pattern) { return name ? [ name ] : expand(pattern); }

describe("Workflow structure", () => {
  const jobs = map(workflows["build-release-artifacts.yml"]?.["jobs"]);
  const options = name => map(map(jobs[name])["with"]);
  const pinsFrom = (consumer, producer) => text(options(consumer)["pins"]).split("\n")
    .filter(line => line.includes("needs." + producer + ".outputs.json"))
    .map(line => line.split(").")[1]?.split(" ")[0]);

  test("Windows LLVM retains its bounded entry point, audited artifacts and consumer pins", () => {
    const job = options("windows-llvm");
    assertProperties(job, { timeout: "330", run: "scripts/run-bounded-native-ci.sh node scripts/ci/windows-llvm.js" });
    assert.deepEqual(words(text(job["upload"])), [ "native-windows-llvm-state-@-audited.tar", "native-windows-llvm-state-@-audited.json" ]);
    assert.deepEqual(pinsFrom("windows-host", "windows-llvm"), [ "bundle_sha256", "manifest_sha256", "admission_sha256" ]);
  });

  test("Linux static DPC++ consumes both pinned prerequisites and supplies the descriptor and every assembly job", () => {
    const job = options("linux-dpcpp"), artifact = "native-linux-dpcpp-static-@.tar";
    assert.deepEqual(map(jobs["linux-dpcpp"])["needs"], [ "linux-sources", "dpcpp-cuda-inputs" ]);
    assert.equal(job["timeout"], "150");
    assert.deepEqual(words(text(job["download"])), [ "native-linux-sdk-state-@-sources.tar", "native-linux-dpcpp-cuda-inputs-@.tar" ]);
    assert.deepEqual(words(text(job["upload"])), [ artifact ]);
    const pin = (name, jobId, field) => "MOM_NATIVE_LINUX_" + name + "_SHA256=$" +
      "{{ fromJSON(needs." + jobId + ".outputs.json)." + field + "_sha256 }}";
    assert.deepEqual(text(job["pins"]).trim().split("\n"), [
      pin("SOURCE_BUNDLE", "linux-sources", "bundle"),
      pin("DPCPP_CUDA_BUNDLE", "dpcpp-cuda-inputs", "bundle"),
      pin("DPCPP_CUDA_MANIFEST", "dpcpp-cuda-inputs", "manifest"),
    ]);
    assert.match(text(job["run"]), /^scripts\/run-bounded-native-ci\.sh node scripts\/run-native-ci\.js stage linux-dpcpp-static$/m);
    assert.doesNotMatch(text(job["run"]), /seal\.js/);
    assert.ok(list(map(jobs["linux-descriptor"])["needs"]).includes("linux-dpcpp"));
    assertRows([ "linux-descriptor", "component-core", "component-acpp-cuda", "component-acpp-hip", "component-dpcpp",
      "component-dpcpp-opencl", "component-oneapi", "linux-application" ], (id) =>
      assert.ok(words(text(options(id)["download"])).includes(artifact), id));
  });

  test("Windows static DPC++ retains its source and toolchain pins and seals the component for assembly", () => {
    const job = options("windows-dpcpp"), artifact = "native-windows-dpcpp-static-@.tar";
    assert.deepEqual(list(map(jobs["windows-dpcpp"])["needs"]).slice().sort(),
      [ "dpcpp-cuda-inputs", "hermes-sdk", "linux-llvm", "linux-sources", "windows-controller" ]);
    assert.deepEqual(pinsFrom("windows-dpcpp", "linux-sources"), [ "bundle_sha256" ]);
    assert.deepEqual(pinsFrom("windows-dpcpp", "dpcpp-cuda-inputs"), [ "bundle_sha256", "manifest_sha256" ]);
    assert.deepEqual(pinsFrom("windows-dpcpp", "linux-llvm"), [ "tools_bundle_sha256", "tools_handoff_sha256" ]);
    assert.deepEqual(pinsFrom("windows-dpcpp", "hermes-sdk"), [ "bundle_sha256" ]);
    const controllerPins = [ ...text(job["pins"]).matchAll(/needs\.windows-controller\.outputs\.(\w+)/g) ].map(match => match[1]);
    assert.deepEqual(controllerPins, [ "io_bundle_sha256", "io_handoff_sha256", "hermes_bundle_sha256", "hermes_handoff_sha256" ]);
    assert.match(text(job["run"]), /node scripts\/ci\/windows-dpcpp\.js build[\s\S]+node scripts\/ci\/windows-dpcpp\.js seal/);
    assert.deepEqual(words(text(job["upload"])), [ artifact ]);
    assert.ok(words(text(options("windows-application")["download"])).includes(artifact));
    assert.deepEqual(pinsFrom("windows-application", "windows-dpcpp"), [ "bundle_sha256", "component_manifest_sha256" ]);
  });

  testValue("release jobs no longer produce or consume source compiler or GNU header handoffs",
    assert.doesNotMatch, () => JSON.stringify(jobs), /(?:linux|windows)-jit\b|gnu-headers|MOM_NATIVE_(?:LINUX|WINDOWS)_(?:JIT|GNU)_/);

  test("every workflow and action parses and every external action is pinned to a full commit", () => {
    assert.ok(Object.keys(workflows).length >= 5);
    for (const { where, step } of allSteps()) {
      const uses = text(step["uses"]);
      if (uses && !uses.startsWith("./")) { assert.match(uses, /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)?@[0-9a-f]{40}$/, where + " " + uses); }
    }
    for (const [ file, workflow ] of Object.entries(workflows)) {
      for (const [ id, job ] of Object.entries(map(workflow["jobs"]))) {
        const uses = text(map(job)["uses"]);
        if (uses) { assert.match(uses, /^\.\/\.github\/workflows\/[a-z0-9-]+\.yml$/, file + ":" + id); }
      }
    }
  });

  testRows("permissions are read-only except the tag and SDK publish and lost-runner rerun jobs", () => Object.entries(workflows),
    ([ file, workflow ]) => {
      const top = map(workflow["permissions"]);
      assert.ok(Object.keys(top).length, file + " declares workflow permissions");
      for (const [ scope, level ] of Object.entries(top)) { assert.ok([ "actions", "contents" ].includes(scope) && level === "read", file + " " + scope); }
      for (const [ id, job ] of Object.entries(map(workflow["jobs"]))) {
        const permissions = map(map(job)["permissions"]);
        const writes = Object.entries(permissions).filter(([ , level ]) => level !== "read");
        if (file === "release.yml" && id === "publish") {
          assert.deepEqual(permissions, { actions: "read", contents: "write" });
          assert.match(text(map(job)["if"]), /startsWith\(github\.ref, 'refs\/tags\/'\)/);
        } else if (file === "sdk.yml" && id === "publish") {
          assert.deepEqual(permissions, { actions: "read", contents: "write" });
          assert.equal(text(map(job)["if"]), "github.ref == 'refs/heads/master'");
        } else if (file === "rerun-lost-runner.yml" && id === "rerun") {
          // One automatic rerun: only a failed first attempt may trigger it.
          assert.deepEqual(permissions, { actions: "write", checks: "read" });
          assert.match(text(map(job)["if"]), /github\.event\.workflow_run\.run_attempt == 1/);
        } else {
          assert.deepEqual(writes, [], file + ":" + id);
        }
      }
    });

  test("every job is bounded and named, checkouts drop credentials and uploads expire", () => {
    for (const [ file, workflow ] of Object.entries(workflows)) {
      for (const [ id, job ] of Object.entries(map(workflow["jobs"]))) {
        const value = map(job), timeout = text(value["timeout-minutes"]);
        if (!value["uses"]) {
          assert.ok(timeout, file + ":" + id + " needs timeout-minutes");
          if (/^\d+$/.test(timeout)) { assert.ok(Number(timeout) <= 345, file + ":" + id + " stays under the 6 h hosted limit"); }
        }
      }
    }
    for (const call of nativeCalls()) {
      const timeout = text(call.with["timeout"]) || "60";
      assert.ok(Number(timeout) >= 10 && Number(timeout) <= 345, call.where);
      // GitHub shows only the reusable job's own name; the caller id keeps each entry distinct.
      assert.equal(text(call.with["name"]), call.where.split(":")[1], call.where + " names its native job");
    }
    for (const { where, step } of allSteps()) {
      const uses = text(step["uses"]);
      if (uses.startsWith("actions/checkout@")) { assert.equal(text(map(step["with"])["persist-credentials"]), "false", where); }
      if (uses.startsWith("actions/upload-artifact@")) {
        // Artifact names are fixed per run, so a re-run attempt replaces what an earlier attempt uploaded.
        assert.equal(text(map(step["with"])["retention-days"]), "3", where);
        assert.equal(text(map(step["with"])["overwrite"]), "true", where);
      }
    }
  });

  test("every downloaded artifact is uploaded by some job", () => {
    const produced = producedArtifacts();
    for (const call of nativeCalls()) {
      for (const name of words(text(call.with["download"]))) { assert.ok(produced.has(name), call.where + " downloads unproduced " + name); }
    }
    for (const { where, step } of allSteps().filter(row => text(row.step["uses"]).startsWith("actions/download-artifact@"))) {
      const options = map(step["with"]);
      const resolve = (value) => value.replace(suffixExpression, "@").replace(/\$\{\{ env\.NATIVE_NAME \}\}/g, "native-linux");
      const name = resolve(text(options["name"])), pattern = resolve(text(options["pattern"]));
      if ((name || pattern).includes("${{")) { continue; }
      const names = downloadedNames(name, pattern);
      assertRows(names.filter(row => !row.includes("*")), (name) =>
        assert.ok(produced.has(name), where + " downloads unproduced " + name));
    }
  });

  testRows("needs and job-output references resolve, and reusable calls match callee inputs", () => Object.entries(workflows),
    ([ file, workflow ]) => {
      const jobs = map(workflow["jobs"]);
      for (const [ id, job ] of Object.entries(jobs)) {
        const value = map(job), needs = list(value["needs"]).map(text), body = JSON.stringify(value);
        for (const need of needs) { assert.ok(Object.hasOwn(jobs, need), file + ":" + id + " needs unknown " + need); }
        for (const match of body.matchAll(/needs\.([A-Za-z0-9_-]+)\.outputs\.([A-Za-z0-9_-]+)/g)) {
          const producer = match[1] || "", key = match[2] || "", source = map(jobs[producer]);
          assert.ok(needs.includes(producer), file + ":" + id + " reads outputs of a job it does not need: " + producer);
          const callee = text(source["uses"]), outputs = callee ?
            map(map(map(workflows[path.basename(callee)]?.["on"])["workflow_call"])["outputs"]) : map(source["outputs"]);
          assert.ok(Object.hasOwn(outputs, key), file + ":" + id + " reads undefined output " + producer + "." + key);
        }
        const callee = text(value["uses"]);
        if (callee) {
          const inputs = map(map(map(workflows[path.basename(callee)]?.["on"])["workflow_call"])["inputs"]), given = map(value["with"]);
          for (const key of Object.keys(given)) { assert.ok(Object.hasOwn(inputs, key), file + ":" + id + " passes unknown input " + key); }
          for (const [ key, input ] of Object.entries(inputs)) {
            if (text(map(input)["required"]) === "true") { assert.ok(Object.hasOwn(given, key), file + ":" + id + " omits " + key); }
          }
        }
      }
      const outputs = map(map(map(workflow["on"])["workflow_call"])["outputs"]);
      for (const [ key, output ] of Object.entries(outputs)) {
        const match = /jobs\.([A-Za-z0-9_-]+)\.outputs\.([A-Za-z0-9_-]+)/.exec(text(map(output)["value"]));
        assert.ok(match && Object.hasOwn(jobs, match[1] || ""), file + " output " + key);
      }
    });

  test("SDK stage jobs restore or pack themselves and an SDK run builds nothing else", () => {
    const { stages } = require("../scripts/ci/sdk-stage");
    const jobs = map(workflows["build-release-artifacts.yml"]?.["jobs"]), names = Object.keys(stages);
    assert.equal(text(map(map(map(map(workflows["build-release-artifacts.yml"]?.["on"])["workflow_call"])["inputs"])["sdk"])["default"]), "none");
    for (const [ id, value ] of Object.entries(jobs)) {
      const job = map(value), options = map(job["with"]);
      if (!names.includes(id)) {
        assert.equal(text(job["if"]), "inputs.sdk == 'none'", id + " is skipped in an SDK run");
        assert.equal(options["stage"], undefined, id);
        continue;
      }
      assert.equal(text(job["uses"]), "./.github/workflows/native-job.yml", id);
      assert.equal(job["if"], undefined, id + " runs in every mode");
      assert.equal(options["stage"], id);
      assert.match(text(options["sdk"]), /^\$\{\{ inputs\.sdk \}\}$/, id);
      assert.match(text(options["stage_deps"]), /^\$\{\{ toJSON\(needs\) \}\}$/, id);
      // A stage is keyed on the stages it needs: each must be a stage itself, or the key would have no identity for it.
      for (const need of list(job["needs"]).map(text)) { assert.ok(names.includes(need), id + " needs " + need + ", which is not a stage"); }
      // Restore writes only plain uploaded files; named (zipped) uploads have no file to restore.
      for (const row of words(text(options["upload"]))) { assert.match(row, /^[A-Za-z0-9._@-]+$/, id + " " + row); }
    }
    const sdk = map(workflows["sdk.yml"]?.["jobs"]);
    assert.equal(text(map(sdk["build"])["uses"]), "./.github/workflows/build-release-artifacts.yml");
    assert.match(text(map(map(sdk["build"])["with"])["sdk"]), /'cold' \|\| 'store'/);
  });

  test("every script and test named by a workflow or action exists", () => {
    const sources = [ ...Object.keys(workflows).map(name => path.join(workflowRoot, name)),
      ...actions.map(([ name ]) => path.join(repo, ".github", "actions", name, "action.yml")) ];
    let count = 0;
    for (const file of sources) {
      for (const match of fs.readFileSync(file, "utf8").matchAll(/(?:^|[\s"'=(])((?:scripts|tests)[\\/][A-Za-z0-9_./\\-]+\.(?:js|sh|ps1|bat))(?![A-Za-z0-9])/g)) {
        count += 1;
        assert.ok(fs.existsSync(path.join(repo, ...(match[1] || "").split(/[\\/]/))), path.basename(file) + " names missing " + match[1]);
      }
    }
    assert.ok(count > 20);
  });
});
