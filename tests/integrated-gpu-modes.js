"use strict";

const { test, assert, assertProperties, mockEnv, withEnv, testCases } = require("./common/host-test");
const compilerPolicy = require("../compiler-policy");
const { PROGPOW_ALGOS } = require("../miner/algorithms");
const gpuTuning = require("../gpu-tuning");
const { integratedPlan } = require("./common/gpu-fixtures");

const {
  TEST_TIMEOUT_MS,
  cloneForDiscreteGpu,
  cloneForIntelIntegrated,
  fastVectorFor,
  gpuAlgos,
} = require("./common/gpu-test-modes");

test.describe("Integrated GPU test modes", { concurrency: false }, () => {
  testCases([
    [ "default integrated tests preserve consensus gold and inherited compact mode is cleared", false ],
    [ "opt-in integrated fixtures use portable gold, bounded labels, and normal timeout", true ],
  ], (_t, portable) => {
    const requested = portable ? "1" : undefined, inherited = portable ? "inherited" : "1";
    withEnv({ MOM_INTEGRATED_PORTABLE_TEST: requested, MOM_SYCL_PORTABLE_TEST: inherited }, () => {
      for (const algo of gpuAlgos) {
        const definition = fastVectorFor(algo);
        assert.ok(definition, `missing fast vector for ${algo}`);
        const original = JSON.stringify(definition);
        const copy = cloneForIntelIntegrated(definition, "gpu2", "sycl-native");
        const { dev, backend } = copy.job;
        assert.equal(copy.gpu, definition.gpu, `${algo} device type`);
        assert.ok(typeof dev === "string" && /^gpu2(?:\*|$)/.test(dev), `${algo} stays on the GPU`);
        assert.equal(backend, "sycl-native", `${algo} backend`);
        assert.ok(copy.env, `${algo} clone env`);
        assert.equal(copy.env["MOM_SYCL_PORTABLE_TEST"], requested, `${algo} compact flag`);
        assert.equal(copy.env["MOM_INTEGRATED_PORTABLE_TEST"], undefined, `${algo} harness env cleanup`);
        if (portable) {
          assert.equal(copy.expected, definition.syclCpuExpected ?? definition.expected, `${algo} gold`);
          assert.match(copy.name, /bounded portable correctness/, `${algo} label`);
          assert.equal(copy.timeoutMs, TEST_TIMEOUT_MS, `${algo} bounded timeout`);
        } else {
          const minimum = [ ...PROGPOW_ALGOS, "etchash" ].includes(algo) ? 3 * 60 * 60 * 1000 : TEST_TIMEOUT_MS;
          assert.equal(copy.timeoutMs, Math.max(definition.timeoutMs || 0, minimum), `${algo} timeout`);
          assert.equal(copy.expected, definition.expected, `${algo} gold`);
          assert.ok(!copy.name.includes("bounded"), `${algo} default label`);
          if (algo === "c29" || algo === "zelhash") {
            assert.equal(gpuTuning.needsPrimaryTuning(dev, algo), true, `${algo} keeps normal auto-tuning`);
          }
        }
        assert.equal(JSON.stringify(definition), original, `${algo} source vector is unchanged`);
      }
      assertProperties(process.env, { MOM_INTEGRATED_PORTABLE_TEST: requested, MOM_SYCL_PORTABLE_TEST: inherited });
    });
  });

  test("portable integrated discovery bypass is limited to the four bounded vectors", async (t) => {
    t.mock.method(compilerPolicy, "selection", () => ({ backend: "sycl" }));
    mockEnv(t, { MOM_INTEGRATED_PORTABLE_TEST: undefined, MOM_REQUIRE_INTEGRATED_GPU_TESTS: undefined });

    async function presentDeviceCases(algo) {
      const plan = await integratedPlan(algo, [{ dev: "gpu2", description: "Intel UHD Graphics 750", integrated: true }]);
      return [ ...plan.values() ].flatMap(({ serial }) => serial);
    }

    const defaultCases = await presentDeviceCases("c29");
    assert.equal(defaultCases.length, 1);
    assert.match(defaultCases[0]?.reason || "", /c29 is not available on Intel UHD Graphics 750/);
    assert.equal(defaultCases[0]?.definitions.length, 0,
      "without the opt-in, existing full-mining discovery remains the gate");

    process.env["MOM_INTEGRATED_PORTABLE_TEST"] = "1";
    process.env["MOM_REQUIRE_INTEGRATED_GPU_TESTS"] = "1";
    const vectors = [
      [ "c29", /c29 portable edge generation/, "gpu2*[seed_workgroup=128;seed_blocks=16]" ],
      [ "zelhash", /zelhash gpu1 gen/, "gpu2*[slots=4160]" ],
      [ "equihash192_7", /equihash192_7 gpu1 generation/, "gpu2*[intensity=1]" ],
      [ "zhash", /zhash gpu1 generation/, "gpu2*[intensity=1]" ],
    ];
    for (const [ algo, expectedName, expectedDevice ] of vectors) {
      const cases = await presentDeviceCases(algo);
      assert.equal(cases.length, 1, `${algo} should retain its present-device bounded vector`);
      const entry = cases[0];
      assert.ok(entry);
      assert.equal(entry.reason, undefined, `${algo} must be attempted, not skipped as unavailable`);
      assert.match(entry.name, /bounded portable vector; full-mining support not implied/);
      assert.equal(entry.definitions.length, 1);
      const definition = fastVectorFor(algo);
      assert.ok(definition);
      assert.match(definition.name, expectedName);
      const selected = entry.select?.(definition);
      assert.ok(selected);
      assert.equal(selected.job["backend"], "sycl");
      const selectedDev = selected.job.dev;
      assert.equal(selectedDev, expectedDevice, `${algo} bounded launch tuning`);
      assert.ok(typeof selectedDev === "string");
      assert.equal(gpuTuning.needsPrimaryTuning(selectedDev, algo), false,
        `${algo} bounded vector must not trigger automatic GPU tuning`);
      assert.equal(selected.expected, definition.syclCpuExpected ?? definition.expected);
      assert.equal(selected.env?.["MOM_SYCL_PORTABLE_TEST"], "1");
      assert.match(selected.name, /bounded portable correctness/);
      assert.equal(process.env["MOM_INTEGRATED_PORTABLE_TEST"], "1");
    }

    const hoohashCases = await presentDeviceCases("hoohash");
    assert.equal(hoohashCases.length, 1);
    assert.match(hoohashCases[0]?.reason || "", /hoohash is not available on Intel UHD Graphics 750/);
    assert.equal(hoohashCases[0]?.required, true);
    assert.equal(hoohashCases[0]?.definitions.length, 0,
      "HooHash FP64/device-USM full-mining gates must not be bypassed");
  });

  test("discrete GPU consensus vectors clear inherited compact-test switches", () => {
    withEnv({ MOM_INTEGRATED_PORTABLE_TEST: "1", MOM_SYCL_PORTABLE_TEST: "1" }, () => {
      const definition = fastVectorFor("kawpow");
      assert.ok(definition);
      const copy = cloneForDiscreteGpu(definition, "intel", "gpu2", "sycl");

      assert.equal(copy.expected, definition.expected);
      assert.ok(copy.env);
      assertProperties(copy.env, { MOM_SYCL_PORTABLE_TEST: undefined, MOM_INTEGRATED_PORTABLE_TEST: undefined });
      assert.equal(copy.gpu, true);
      assertProperties(process.env, { MOM_INTEGRATED_PORTABLE_TEST: "1", MOM_SYCL_PORTABLE_TEST: "1" });
    });
  });
});
