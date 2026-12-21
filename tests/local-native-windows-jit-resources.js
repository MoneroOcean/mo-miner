"use strict";

const test = require("node:test"), assert = require("node:assert/strict"),
  fs = require("node:fs"), path = require("node:path");
const local = require("../scripts/build-local-native-sdk"),
  { fileHash, buildFileInputs, sourceInputs } = require("../scripts/build-source-inputs"),
  { localWindowsJitResourcePaths, buildLocalWindowsJitResources } =
    require("../scripts/build-local-native-windows-jit-resources"),
  { jitSourceInputs } = require("../scripts/native-jit-sdk");

const { repo, write, save, jitTools, writeFiles } = require("./common/local-native-windows");
const linuxTarget = "x86_64-unknown-linux-gnu", windowsTarget = "x86_64-w64-windows-gnu";

/** @param {import("node:test").TestContext} t @param {(audit:number)=>string} [sourceDate] */
function fixture(t, sourceDate = () => "20261114") {
  const workspace = fs.mkdtempSync(path.join("/tmp", "mom-local-windows-jit-")),
    support = local.supportPaths(workspace),
    { linuxJitResources: linuxRoot, compilerFetch, compilerSources, buildInputs, llvmSdk } = support,
    { dpcppRoot, cudaRoot } = local.localDpcppCudaState(support),
    manifest = path.join(support.dpcppCudaRoot, "inputs.json"),
    tools = jitTools(path.join(workspace, "fixture-tools")),
    resourceRoot = path.join(linuxRoot, "resources"), base = path.join(linuxRoot, "base"),
    localSdk = { workspace, compilerFetch, compilerSources, buildInputs, llvmSdk },
    counts = {
      dpcpp: 0, linux: 0, gnuBuild: 0, gnuAudit: 0,
      emitterBuild: 0, resourceBuild: 0, resourceAudit: 0, scope: 0,
    };
  t.after(() => fs.rmSync(workspace, { recursive: true, force: true }));
  for (const dir of [
    path.join(workspace, "sources"), path.join(dpcppRoot, "bin"), path.join(cudaRoot, "include"),
    path.join(base, "base/include"), path.join(base, "base/lib/clang/23/include"),
  ]) { fs.mkdirSync(dir, { recursive: true }); }
  write(path.join(workspace, ".mom-native-sdk-workspace.json"),
    JSON.stringify({ version: 1, checkout: fs.realpathSync(repo) }) + "\n");
  write(path.join(dpcppRoot, "include/sycl/sycl.hpp"), "fixture SYCL header\n");
  write(manifest, JSON.stringify({ version: 1, target: "fixture-local-dpcpp-input", buildOnly: true,
    source: { origin: "workspace-prepared-receipts", workspaceRoot: workspace }}) + "\n");
  write(path.join(base, "base-manifest.json"), JSON.stringify({ version: 1, files: []}) + "\n");
  const resourceManifest = write(path.join(resourceRoot, "manifest.json"), "{}\n");
  for (const file of Object.values(tools)) { write(file, "#!/bin/sh\nexit 0\n", 0o755); }

  /** @typedef {NonNullable<Parameters<typeof buildLocalWindowsJitResources>[2]>} Dependencies */
  /** @type {NonNullable<Dependencies["buildGnu"]>} */
  const buildGnu = (state, target) => {
    counts.gnuBuild++;
    assert.equal(target, windowsTarget);
    fs.mkdirSync(state.root, { recursive: false });
    const header = write(
      path.join(state.root, "include/mom-system-target/windows.h"), "fixture Windows target header\n",
    );
    writeFiles(state.root, {
      "licenses/mingw-w64-common/copyright": "fixture package terms\n",
      "target-headers.json": JSON.stringify([ header ]) + "\n",
      "result.json": "fixture GNU receipt\n", "copyrights.json": "fixture copyright receipt\n",
    });
    return auditGnu({ root: state.root }, windowsTarget);
  };
  /** @type {NonNullable<Dependencies["auditGnu"]>} */
  const auditGnu = (state, target) => {
    counts.gnuAudit++;
    assert.equal(target, windowsTarget);
    const root = state.root, header = path.join(root, "include/mom-system-target/windows.h"), noticePath = path.join(root, "licenses/mingw-w64-common/copyright");
    for (const file of [ path.join(root, "result.json"), path.join(root, "copyrights.json"), path.join(root, "target-headers.json"), header, noticePath ]) {
      assert.ok(fs.lstatSync(file).isFile());
    }
    return /** @type {ReturnType<typeof auditGnu>} */ ({
      headers: {
        root, target: windowsTarget, files: [{
          source: header, virtual: "include/mom-system-target/windows.h",
          package: "mingw-w64-common", sha256: fileHash(header), bytes: fs.statSync(header).size,
        }],
      },
      notices: [{ package: "mingw-w64-common", path: noticePath, sha256: fileHash(noticePath) }],
    });
  };
  /** @type {NonNullable<Dependencies["buildEmitter"]>} */
  const buildEmitter = (sdk, output, environment, headers) => {
    const targetHeaders = /** @type {string[]} */ (headers);
    counts.emitterBuild++;
    assert.equal(environment?.["MOM_AOT_BUILD_ONLY"], "1"); assert.equal(environment?.["MOM_BUILD_JOBS"], "2");
    assert.equal(environment?.["OMP_NUM_THREADS"], "2");
    fs.mkdirSync(output);
    const compiler = write(path.join(sdk, "bin/clang++"), "fixture DPC++ clang++\n", 0o755),
      sycl = path.join(sdk, "include/sycl/sycl.hpp"),
      fixtureFile = write(path.join(output, "native-kawpow-source"), "fixture emitter executable\n");
    const leaves = [
        ...new Set([
          ...jitSourceInputs, "scripts/native-jit-sdk.js",
          "scripts/build-source-inputs.js", "scripts/build-environment.js",
        ]),
      ],
      inputs = [ process.execPath, compiler, sycl, ...targetHeaders, ...leaves.map(name => path.join(repo, name)) ]
        .map(file => fs.realpathSync(file)),
      receipt = {
        version: 1, fixture: fixtureFile, fixtureSha256: fileHash(fixtureFile),
        compiler, compilerSha256: fileHash(compiler),
        inputs: buildFileInputs(inputs), recipe: sourceInputs(repo, [], leaves), targetHeaders,
        buildOnly: true, executed: false, publicationQualified: false, scope: "fixture-only emitter, not compiled",
      };
    save(path.join(output, "result.json"), receipt);
    return receipt;
  };
  /** @satisfies {Dependencies} */
  const dependencies = {
    environment: { PATH: "/usr/bin:/bin" }, verifyScope() { counts.scope++; },
    validateTools(selected) { local.localJitToolsReceipt(selected); },
    auditDpcpp(state, admitted) {
      counts.dpcpp++;
      assert.equal(state.workspaceRoot, workspace); assert.equal(admitted.source.origin, "workspace-prepared-receipts");
      assert.equal(arguments.length, 2, "local source provenance must not be treated as an external CI manifest pin");
      return admitted;
    },
    auditLinux(state, selectedTools, env) {
      counts.linux++;
      assert.equal(state.root, linuxRoot); assert.equal(selectedTools, tools); assert.equal(arguments.length, 3);
      assert.equal(env["MOM_AOT_BUILD_ONLY"], "1"); assert.equal(env["MOM_BUILD_JOBS"], "2");
      const manifestHash = fileHash(resourceManifest);
      return /** @type {any} */ ({
        resources: {
          target: linuxTarget, directory: resourceRoot, overlay: path.join(resourceRoot, "overlay"),
          manifestHash, inputs: { [resourceManifest]: manifestHash },
        },
        sourceDate: sourceDate(counts.linux), fingerprints: { [manifest]: fileHash(manifest) },
      });
    },
    buildGnu, auditGnu, buildEmitter,
    /** @returns {any} The coordinator only consumes the written manifest. */
    prepareResources(_profile, output) {
      counts.resourceBuild++; fs.mkdirSync(output);
      fs.writeFileSync(path.join(output, "manifest.json"), "fixture Windows JIT resource manifest\n");
    },
    verifyResources(root, target) {
      counts.resourceAudit++;
      assert.equal(target, windowsTarget);
      return /** @type {ReturnType<NonNullable<Dependencies["verifyResources"]>>} */ ({
        target, directory: root, manifestHash: fileHash(path.join(root, "manifest.json")),
      });
    },
  };
  return { workspace, paths: localWindowsJitResourcePaths(workspace), localSdk, tools, dependencies, counts, manifest };
}

test.describe("Local Linux-hosted Windows source-JIT resources", { concurrency: false, skip: process.platform !== "linux" }, () => {
  test("uses stable workspace paths without a CI run suffix", () => {
    const paths = localWindowsJitResourcePaths("/tmp/mom-local-workspace");
    assert.equal(paths.root, "/tmp/mom-local-workspace/windows-jit-resources");
    assert.equal(paths.gnu, path.join(paths.root, "windows-gnu-headers"));
    assert.equal(paths.resources, path.join(paths.root, "resources"));
    assert.throws(() => localWindowsJitResourcePaths("relative-workspace"), /canonical and absolute/);
  });

  test("checks the memory scope before validating SDK context or tools", t => {
    const selected = fixture(t); let toolsChecked = false;
    assert.throws(() => buildLocalWindowsJitResources(null, selected.tools, {
      verifyScope() { throw new Error("fixture memory scope missing"); }, validateTools() { toolsChecked = true; },
    }), /fixture memory scope missing/);
    assert.equal(toolsChecked, false);
  });

  test("builds once, retains original receipts and reuses only after full re-admission", t => {
    const selected = fixture(t), first = buildLocalWindowsJitResources(selected.localSdk, selected.tools, selected.dependencies),
      countsAfterBuild = { ...selected.counts }, second = buildLocalWindowsJitResources(selected.localSdk, selected.tools, selected.dependencies);
    assert.equal(first.reused, false); assert.equal(second.reused, true);
    assert.equal(first.target, windowsTarget); assert.equal(first.buildOnly, true); assert.equal(first.executed, false);
    assert.equal(first.publicationQualified, false);
    assert.equal(first.dpcpp.sourceOrigin.origin, "workspace-prepared-receipts");
    assert.equal(first.dpcpp.manifestFile, selected.manifest);
    assert.equal(second.dpcpp.manifestFile, selected.manifest);
    assert.equal(first.dpcpp.manifestSha256, fileHash(selected.manifest));
    assert.equal(second.dpcpp.manifestSha256, fileHash(selected.manifest));
    assert.equal(first.profile.record.target, windowsTarget);
    assert.equal(JSON.stringify(first).includes("runAttempt"), false);
    assert.equal(selected.counts.gnuBuild, 1); assert.equal(selected.counts.emitterBuild, 1); assert.equal(selected.counts.resourceBuild, 1);
    assert.ok(selected.counts.dpcpp > countsAfterBuild.dpcpp); assert.ok(selected.counts.linux > countsAfterBuild.linux);
    assert.ok(selected.counts.gnuAudit > countsAfterBuild.gnuAudit); assert.ok(selected.counts.resourceAudit > countsAfterBuild.resourceAudit);
  });

  test("rejects changed local DPC++ source provenance before creating managed output", t => {
    const selected = fixture(t), manifest = JSON.parse(fs.readFileSync(selected.manifest, "utf8"));
    manifest.source = { origin: "source-tar", workspaceRoot: selected.workspace };
    fs.writeFileSync(selected.manifest, JSON.stringify(manifest) + "\n");
    assert.throws(() => buildLocalWindowsJitResources(selected.localSdk, selected.tools, selected.dependencies), /original prepared-receipt DPC\+\+ source provenance/);
    assert.equal(fs.existsSync(selected.paths.root), false); assert.equal(selected.counts.dpcpp, 0); assert.equal(selected.counts.gnuBuild, 0);
  });

  test("preserves partial or unknown managed output instead of repairing it", t => {
    const selected = fixture(t); fs.mkdirSync(selected.paths.root); fs.writeFileSync(path.join(selected.paths.root, "unknown"), "preserve\n");
    assert.throws(() => buildLocalWindowsJitResources(selected.localSdk, selected.tools, selected.dependencies), /incomplete or contains unknown entries/);
    assert.equal(fs.readFileSync(path.join(selected.paths.root, "unknown"), "utf8"), "preserve\n");
    assert.equal(selected.counts.dpcpp, 0); assert.equal(selected.counts.gnuBuild, 0);
  });

  test("does not return a handoff if the original local input graph changes during production", t => {
    const selected = fixture(t, audit => audit > 1 ? "20261115" : "20261114");
    assert.throws(() => buildLocalWindowsJitResources(selected.localSdk, selected.tools, selected.dependencies), /changed during producer admission/);
    assert.equal(fs.existsSync(selected.paths.root), true);
    assert.equal(selected.counts.gnuBuild, 1); assert.equal(selected.counts.emitterBuild, 1);
  });

  test("rejects a stale cached profile without rebuilding or replacing preserved outputs", t => {
    const selected = fixture(t); buildLocalWindowsJitResources(selected.localSdk, selected.tools, selected.dependencies);
    const before = { ...selected.counts }; fs.writeFileSync(selected.paths.profile, "{}\n");
    assert.throws(() => buildLocalWindowsJitResources(selected.localSdk, selected.tools, selected.dependencies), /profile differs from its admitted producer inputs/);
    assert.deepEqual({ gnuBuild: selected.counts.gnuBuild, emitterBuild: selected.counts.emitterBuild, resourceBuild: selected.counts.resourceBuild },
      { gnuBuild: before.gnuBuild, emitterBuild: before.emitterBuild, resourceBuild: before.resourceBuild });
    assert.equal(fs.readFileSync(selected.paths.profile, "utf8"), "{}\n");
  });

  test("preserves producer output when final resource admission fails", t => {
    const selected = fixture(t), dependencies = { ...selected.dependencies,
      verifyResources() { throw new Error("fixture resource admission failed"); } };
    assert.throws(() => buildLocalWindowsJitResources(selected.localSdk, selected.tools, dependencies), /fixture resource admission failed/);
    assert.equal(fs.existsSync(selected.paths.root), true);
    assert.equal(fs.existsSync(path.join(selected.paths.root, "resource-profile.json")), true);
    assert.equal(fs.existsSync(path.join(selected.paths.root, "resources")), true);
  });
});
