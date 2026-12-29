"use strict";

const {
  test, assert, fs, path, assertFields, assertProperties, assertRows, assertThrowsEach, compilePrivateFixture,
  plainTempDir, writeFiles,
} = require("./common/host-test");
const childProcess = require("node:child_process");
const os = require("node:os");
const opts = require("../opts");
const { testJobApi } = require("./common/gpu-fixtures");
const { cppWarnings, spawnOk } = require("./common/cpp-source");
const { cudaHeader } = require("./common/rest-compile-cuda");

test.describe("NVIDIA compatibility", { concurrency: false }, () => {
  const rtcSymbols = [ "nvrtcCreateProgram", "nvrtcCompileProgram", "nvrtcGetProgramLogSize", "nvrtcGetProgramLog",
    "nvrtcGetPTXSize", "nvrtcGetPTX", "nvrtcGetCUBINSize", "nvrtcGetCUBIN", "nvrtcGetNumSupportedArchs",
    "nvrtcGetSupportedArchs", "nvrtcDestroyProgram", "nvrtcVersion" ];
  const cudaStubHeaders = {
    "cuda.h": cudaHeader,
    "nvrtc.h": "#pragma once\n#include <cstddef>\nusing nvrtcProgram=void*; using nvrtcResult=int;\ninline constexpr int NVRTC_SUCCESS=0;\n" +
      rtcSymbols.map((n) => `nvrtcResult ${n}(...);`).join("\n") + "\nconst char* nvrtcGetErrorString(...);\n",
  };
  const fixtureTree = (t, prefix, files) => { const root = plainTempDir(t, prefix); writeFiles(root, files, "test"); return root; };
  const runOptions = { encoding: "utf8", timeout: 10000 };
  const runCudaFixture = (t, name, headers, fixture, defines) =>
    spawnOk(compilePrivateFixture(fixtureTree(t, `mom-${name}-`, { ...cudaStubHeaders, ...headers }), fixture, name, [ ...cppWarnings, ...defines ]), [], runOptions, name).stdout;
  const nonWindows = { skip: process.platform === "win32" };

  test("Windows System32 CUDA loader, ACPP/DPC++ native device interop, and AdaptiveCpp wrapper routing hold", nonWindows, (t) => {
    const winHeader = "#pragma once\nusing HMODULE = struct mock_module*; using FARPROC = void (*)();\ninline constexpr unsigned long LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x800;\nHMODULE LoadLibraryExA(const char*, void*, unsigned long); HMODULE LoadLibraryA(const char*); FARPROC GetProcAddress(HMODULE, const char*);\n";
    assert.match(runCudaFixture(t, "cuda-windows-loader", { "windows.h": winHeader }, "cuda-driver-windows-loader.cpp", [ "-D_WIN32", "-DMOM_SYCL_HAS_CUDA" ]),
      /CUDA driver loaded from System32 only/);

    const interopHeaders = {
      "sycl/sycl.hpp": "#pragma once\n#include <stdexcept>\nnamespace sycl { enum class backend {cuda, ext_oneapi_cuda, other}; inline int native_calls=0;\n" +
        "struct device { backend kind; int native; bool throws=false; backend get_backend() const {return kind;} };\n" +
        'template<backend B> int get_native(const device& d) { ++native_calls; if(d.throws || d.kind!=B) throw std::runtime_error("interop"); return d.native; } }\n',
      "dlfcn.h": "#pragma once\ninline constexpr int RTLD_NOW=2, RTLD_LOCAL=0;\nvoid* mock_dlopen(const char*,int); void* mock_dlsym(void*,const char*);\n#define dlopen mock_dlopen\n#define dlsym mock_dlsym\n",
    };
    for (const [ lane, defines ] of [[ "acpp", [ "-DMOM_SYCL_ADAPTIVECPP", "-DMOM_SYCL_ADAPTIVECPP_CUDA" ]], [ "dpcpp", [ "-DMOM_SYCL_HAS_CUDA" ]]]) {
      assert.match(runCudaFixture(t, `nvidia-interop-${lane}`, interopHeaders, "nvidia-feature-interop.cpp", defines), /selected-device nonzero native IDs.*PASS/);
    }

    const temp = plainTempDir(t, "mom-acpp-cuda-args-"), wrapper = path.join(__dirname, "../scripts/cxx-adaptivecpp.sh"), host = path.join(temp, "host-cxx");
    fs.writeFileSync(path.join(temp, "acpp"), '#!/bin/sh\nprintf "ACPP\\n"\nprintf "%s\\n" "$@"\n', { mode: 0o755 });
    fs.writeFileSync(host, '#!/bin/sh\nprintf "HOST\\n"\nprintf "%s\\n" "$@"\n', { mode: 0o755 });
    const invoke = (backend, cuda, args) => spawnOk("bash", [ wrapper, ...args ], {
      ...runOptions, env: { ...process.env, PATH: temp + path.delimiter + (process.env["PATH"] || ""),
        MOM_ADAPTIVE_BACKEND: backend, MOM_ADAPTIVE_HOST_CXX: host, CUDA_PATH: cuda, MOM_ROCM_ROOT: "/fixture/rocm root" },
    }).stdout.trimEnd().split("\n");
    const sdk = "/fixture/cuda sdk", compile = [ "-c", "sycl/pearlhash/pearlhash.cpp", "-Ioriginal", "-o", "pearl.o" ], link = [ "-shared", "pearl.o", "-o", "mom.node" ];
    for (const cuda of [ "", sdk ]) {
      assertRows([ compile, link ], (args) => assert.deepEqual(invoke("cuda", cuda, [ "-fsycl", ...args ]), [ "ACPP", `-I${cuda || "/usr/local/cuda"}/include`, ...args ]));
    }
    const nativeArgs = [ "-c", "native/core.cpp", "-o", "core.o" ];
    assert.deepEqual(invoke("cuda", sdk, nativeArgs), [ "HOST", ...nativeArgs ]);
    assert.deepEqual(invoke("hip", sdk, [ "-fsycl", ...compile ]), [ "ACPP", "-I/fixture/rocm root/include", "-L/fixture/rocm root/lib", ...compile ]);
  });

  const policyPath = require.resolve("../compiler-policy"), PLATFORMS = [ "linux", "win32" ];
  const pearlNativeDir = path.join(os.tmpdir(), "mom-pearl-routing-fixture");
  const pearlProfile = { m: 131072, n: 524288, k: 8192, rank: 128 };
  const scalarSms = [ 0, 50, 52, 60 ], packedSms = [ 61, 70, 75, 79 ];

  function loadPolicy(fixture = { status: 0, stdout: "", stderr: "" }) {
    const prev = require.cache[policyPath], origSpawn = childProcess.spawnSync, calls = [];
    delete require.cache[policyPath];
    childProcess.spawnSync = (command, args, options) => {
      const call = { command, args: args ? [ ...args ] : [], options: options || {}};
      calls.push(call);
      return typeof fixture === "function" ? fixture(call) : fixture;
    };
    try { return { policy: require(policyPath), calls }; } finally {
      childProcess.spawnSync = origSpawn;
      delete require.cache[policyPath];
      if (prev) { require.cache[policyPath] = prev; }
    }
  }

  const nvidiaEnv = (root, sm) => ({ MOM_GPU_BACKEND: "nvidia", MOM_NATIVE_DIR: root, ...(sm ? { MOM_NVIDIA_COMPUTE_CAPABILITY: String(sm) } : {}) });

  function assertPearlRouting(policy, env, platform, { requested, backend, compiler, addon, gpuIndex }) {
    const opt = opts.create_default_opts();
    opt.job = { ...opt.job, dev: "gpu1", backend: requested };
    const api = testJobApi(env, { opt, policy, platform });
    const job = api.prepareTestJob({ ...opt.job, algo: "pearlhash" }), worker = api.workerRuntimeEnv("pearlhash", "gpu1");
    assert.ok(job.backend_request === requested && job.backend === (requested === "auto" ? backend : "sycl"));
    assert.deepEqual({ m: job.intensity, n: job.pearlhash_n, k: job.pearlhash_k, rank: job.pearlhash_rank }, pearlProfile);
    assertFields(worker, {
      MOM_NATIVE_PATH: addon, MOM_SYCL_COMPILER: compiler, CUDA_VISIBLE_DEVICES: gpuIndex, MOM_GPU_INDEX: "0",
      ACPP_VISIBILITY_MASK: compiler === "acpp-cuda" ? "cuda" : undefined,
      ONEAPI_DEVICE_SELECTOR: compiler === "dpcpp" ? "cuda:0" : undefined,
    });
    assert.deepEqual(Object.keys(worker).filter((n) => n.startsWith("MOM_PEARLHASH_")), []);
  }

  test("PearlHash NVIDIA capability boundaries and unknown-query fallbacks route workers and wire backends across Linux and Windows", (t) => {
    const mockState = { addon: "" };
    t.mock.method(fs, "existsSync", (file) => String(file) === mockState.addon);
    const nativeModules = () => Object.keys(require.cache).filter((f) => f.endsWith(".node"));
    const unknownQueries = [
      { status: 1, stdout: "12.0\n", stderr: "query failed" },
      { status: null, stdout: "12.0\n", error: { code: "ETIMEDOUT" }},
      { status: 0, stdout: "12.0\ninvalid\n7.0\n" },
    ];
    for (const platform of PLATFORMS) {
      const cases = [
        ...scalarSms.map((sm) => ({ sm, compiler: "acpp-cuda", backend: "sycl", fixture: { status: 0, stdout: `${Math.floor(sm / 10)}.${sm % 10}\n` }})),
        ...packedSms.map((sm) => ({ sm, compiler: "acpp-cuda", backend: "sycl-native", fixture: { status: 0, stdout: `${Math.floor(sm / 10)}.${sm % 10}\n` }})),
        ...[ 80, 86, 89, 120 ].map((sm) => ({ sm, compiler: "dpcpp", backend: platform === "linux" && (sm === 86 || sm === 89) ? "auto" : "native",
          fixture: { status: 0, stdout: `${Math.floor(sm / 10)}.${sm % 10}\n` }})),
        ...unknownQueries.map((fixture) => ({ sm: undefined, compiler: "acpp-cuda", backend: "sycl", fixture })),
      ];
      for (const { sm, compiler, backend, fixture } of cases) {
        const before = nativeModules(), { policy, calls } = loadPolicy(fixture), failed = sm === undefined;
        const gpuIndex = failed ? "0" : "2", env = { ...nvidiaEnv(pearlNativeDir), MOM_GPU_INDEX: gpuIndex };
        const addon = path.join(pearlNativeDir, compiler, "mom.node");
        mockState.addon = addon;
        if (failed) {
          assert.equal(policy.nvidiaComputeCapability(env), null);
        } else {
          assertFields(policy.selection("pearlhash", "nvidia", platform, sm), { key: compiler, addon: `${compiler}/mom.node`, backend, pearlhashProfile: pearlProfile });
        }
        assertRows(failed ? [ "auto" ] : [ "auto", "sycl" ], (requested) =>
          assertPearlRouting(policy, env, platform, { requested, backend, compiler, addon, gpuIndex }));
        assert.ok(calls.length === 1 && calls[0]?.command === "nvidia-smi");
        assert.deepEqual(nativeModules(), before);
      }
    }
  });

  test("capability overrides, invalid rows, physical minimums, UUID masks, and query failures enforce conservative SM discovery", (t) => {
    {
      const { policy, calls } = loadPolicy({ status: 0, stdout: "7.0\n8.0\n", stderr: "" });
      for (const [ v, exp ] of [[ "7", 70 ], [ "7.0", 70 ], [ "70", 70 ], [ "12.0", 120 ], [ "120", 120 ], [ "  7.5 \t", 75 ]]) {
        assert.equal(policy.nvidiaComputeCapability({ MOM_NVIDIA_COMPUTE_CAPABILITY: v }), exp, v);
      }
      assertThrowsEach((v) => policy.nvidiaComputeCapability({ MOM_NVIDIA_COMPUTE_CAPABILITY: v }),
        [ "0", "0.0", "0.7", "-7", "7.", "7.00", "7.5.0", ".5", "1e2", "9007199254740992", { toString: () => "8.0" }], /Invalid MOM_NVIDIA_COMPUTE_CAPABILITY/);
      assertThrowsEach((idx) => policy.nvidiaComputeCapability({ MOM_GPU_INDEX: idx }), [ "-1", "no", "1024" ], /Invalid MOM_GPU_INDEX/);
      assertThrowsEach((sm) => Reflect.apply(policy.selection, null, [ "etchash", "nvidia", "linux", sm ]),
        [ NaN, Infinity, -1, 70.5, "70" ], /Invalid NVIDIA compute capability/);
      assert.ok(policy.selection("etchash", "nvidia", "linux", 0)?.key === "acpp-cuda" && policy.selection("etchash", "nvidia", "linux", null));
      assert.equal(calls.length, 0);
    }

    for (const [ stdout, indices ] of [[ "\n7.0\n8.0", [ undefined, "0", "1", "2", "3" ]], [ "7.0\nbad\n8.0\n\n", [ undefined, "0", "1", "2", "3", "4" ]]]) {
      const { policy, calls } = loadPolicy({ status: 0, stdout, stderr: "" });
      assertRows(indices, (idx) => assert.equal(policy.nvidiaComputeCapability(idx === undefined ? {} : { MOM_GPU_INDEX: idx }), null));
      assert.ok(calls.length === 1 && calls[0]?.command === "nvidia-smi");
      assert.deepEqual(calls[0]?.args, [ "--query-gpu=compute_cap", "--format=csv,noheader,nounits" ]);
      assert.deepEqual(calls[0]?.options, { encoding: "utf8", timeout: 2000, windowsHide: true });
    }

    for (const rows of [ "12.0\n7.0\n", "7.0\n12.0\n", "12.0\n8.0\n", "12.0\n" ]) {
      const { policy, calls } = loadPolicy({ status: 0, stdout: rows });
      const expected = rows.includes("7.0") ? 70 : rows.includes("8.0") ? 80 : 120;
      for (const index of [ undefined, "0", "1", "1023" ]) {
        for (const mask of [ undefined, "", "-1", "1", "1,0", "GPU-1234", "0,2,-1,1" ]) {
          assertRows([ undefined, "FASTEST_FIRST", "PCI_BUS_ID" ], (order) =>
            assert.equal(policy.nvidiaComputeCapability({ MOM_GPU_INDEX: index, CUDA_VISIBLE_DEVICES: mask, CUDA_DEVICE_ORDER: order }), expected));
        }
      }
      assert.equal(policy.nvidiaComputeCapability({ MOM_GPU_INDEX: "0", CUDA_VISIBLE_DEVICES: "1", MOM_NVIDIA_COMPUTE_CAPABILITY: "120" }), 120);
      assert.equal(calls.length, 1);
    }

    const first = "GPU-8932f937-d72c-4106-c12f-20bd9faed9f6", second = "GPU-12345678-9abc-def0-1234-567890abcdef";
    const uuidLoad = loadPolicy(({ args }) => ({
      status: 0, stdout: args.includes(`--id=${first}`) ? "7.5" : args.includes(`--id=${second}`) ? "8.0" : "5.0\n7.5\n8.0",
    }));
    assertRows([ "1", "GPU-1234", first.toLowerCase(), first + "\n", `${first},${second}` ],
      (mask) => assert.equal(uuidLoad.policy.nvidiaComputeCapability({ CUDA_VISIBLE_DEVICES: mask }), 50));
    assert.equal(uuidLoad.policy.nvidiaComputeCapability({ CUDA_VISIBLE_DEVICES: first }), 75);
    assert.equal(uuidLoad.policy.nvidiaComputeCapability({ CUDA_VISIBLE_DEVICES: second }), 80);
    assert.equal(uuidLoad.policy.nvidiaComputeCapability({ CUDA_VISIBLE_DEVICES: first }), 75);
    assert.equal(uuidLoad.calls.length, 3);

    for (const fixture of [{ status: 1, stdout: "7.0" }, { status: 0, stdout: "7.0\n8.0" }, { status: 0, stdout: "N/A" }]) {
      const { policy, calls } = loadPolicy(fixture), mask = { CUDA_VISIBLE_DEVICES: first };
      assert.ok(policy.nvidiaComputeCapability(mask) === null && policy.nvidiaComputeCapability(mask) === null && calls.length === 1);
    }

    const root = fixtureTree(t, "mom-nvidia-compat-", [ "acpp-cuda/mom.node" ]);
    for (const fixture of [
      { status: 1, stdout: "80\n", stderr: "nvidia-smi failed" }, { status: 0, stdout: "80\n", stderr: "", error: { code: "EPERM" }},
      { status: null, stdout: "80\n", stderr: "", error: { code: "ETIMEDOUT" }}, { status: null, stdout: "", stderr: "", error: { code: "ENOENT" }},
    ]) {
      const { policy, calls } = loadPolicy(fixture);
      assert.ok(policy.nvidiaComputeCapability({}) === null && policy.nvidiaComputeCapability({ MOM_GPU_INDEX: "0" }) === null);
      const worker = policy.workerEnv("etchash", nvidiaEnv(root), "linux");
      assert.equal(worker["MOM_SYCL_COMPILER"], "acpp-cuda");
      assert.match(worker["MOM_NATIVE_PATH"] || "", /[\\/]acpp-cuda[\\/]mom\.node$/);
      assert.equal(calls.length, 1);
    }
  });

  test("vendor mask isolation and missing/explicit worker rules hold across platforms", (t) => {
    let allExist = true;
    const exists = t.mock.method(fs, "existsSync", () => allExist);
    const { policy, calls } = loadPolicy({ status: 0, stdout: "12.0\n7.0\n" });
    for (const gpu of [ "nvidia", "amd" ]) {
      const visible = gpu === "nvidia" ? "CUDA_VISIBLE_DEVICES" : "HIP_VISIBLE_DEVICES";
      const original = { MOM_GPU_BACKEND: gpu, MOM_GPU_INDEX: "0002" }, isolated = policy.vendorDeviceEnv(original);
      assert.deepEqual(isolated, { [visible]: "2", MOM_GPU_INDEX: "0" });
      assert.deepEqual(original, { MOM_GPU_BACKEND: gpu, MOM_GPU_INDEX: "0002" });
      assert.deepEqual(policy.vendorDeviceEnv({ ...original, ...isolated }), { MOM_GPU_INDEX: "0" });
      for (const name of gpu === "amd" ? [ visible, "CUDA_VISIBLE_DEVICES" ] : [ visible ]) {
        for (const mask of [ "", "-1", "0,1", "1,0", "0,2,-1,1", "99,0", "GPU-one,GPU-two" ]) {
          const env = { MOM_GPU_BACKEND: gpu, [name]: mask };
          assert.deepEqual(policy.vendorDeviceEnv(env), {});
          assert.equal(Object.hasOwn(policy.workerEnv("octopus", env), name), false);
          assert.throws(() => policy.vendorDeviceEnv({ ...env, MOM_GPU_INDEX: "0" }), /cannot safely select within inherited .*single-device visibility mask/);
          assert.equal(env[name], mask);
        }
        for (const mask of [ "2", "GPU-1234", "MIG-GPU-1234/1/2", "bad", "9999" ]) {
          const env = { MOM_GPU_BACKEND: gpu, MOM_GPU_INDEX: "0", [name]: mask };
          assert.deepEqual(policy.vendorDeviceEnv(env), { MOM_GPU_INDEX: "0" });
          assert.throws(() => policy.vendorDeviceEnv({ ...env, MOM_GPU_INDEX: "1" }), /cannot safely select within inherited/);
          assert.equal(env[name], mask);
        }
      }
      for (const platform of PLATFORMS) {
        const worker = policy.workerEnv("octopus", original, platform);
        assert.ok(worker[visible] === "2" && worker["MOM_GPU_INDEX"] === "0" && worker["MOM_SYCL_COMPILER"] === (gpu === "nvidia" ? "acpp-cuda" : "acpp-hip"));
        const repeated = policy.workerEnv("octopus", { ...original, ...worker, MOM_NATIVE_PATH: undefined }, platform);
        assert.ok(repeated[visible] === undefined && repeated["MOM_GPU_INDEX"] === "0");
      }
    }
    assert.throws(() => policy.vendorDeviceEnv({ MOM_GPU_BACKEND: "amd", MOM_GPU_INDEX: "0", HIP_VISIBLE_DEVICES: "2", CUDA_VISIBLE_DEVICES: "0,1" }), /inherited CUDA_VISIBLE_DEVICES/);
    assertFields(loadPolicy({ status: 0, stdout: "12.0\n8.0\n" }).policy.workerEnv("octopus", {
      MOM_GPU_BACKEND: "nvidia", MOM_GPU_INDEX: "2", CUDA_DEVICE_ORDER: "FASTEST_FIRST",
    }), { MOM_SYCL_COMPILER: "dpcpp", CUDA_VISIBLE_DEVICES: "2", ONEAPI_DEVICE_SELECTOR: "cuda:0", CUDA_DEVICE_ORDER: undefined });
    assert.equal(calls.length, 1);

    allExist = false;
    for (const platform of PLATFORMS) {
      const failed = loadPolicy({ status: 1, stdout: "80\n", stderr: "nvidia-smi failed" });
      const base = nvidiaEnv("/missing-native-dir");
      assert.throws(() => failed.policy.workerEnv("etchash", { ...base, MOM_NVIDIA_COMPUTE_CAPABILITY: "75" }, platform), /Missing .* for nvidia\/etchash: .*SM75.*SM80/);
      assert.throws(() => failed.policy.workerEnv("etchash", base, platform), /Missing .* for nvidia\/etchash: .*unknown NVIDIA compute capability.*SM80/);
      assert.equal(failed.calls.length, 1);

      const modernBase = nvidiaEnv("/missing-native-dir", 80);
      assert.deepEqual(failed.policy.workerEnv("etchash", modernBase, platform), {});
      assert.throws(() => failed.policy.workerEnv("etchash", { ...modernBase, MOM_COMPILER_POLICY_STRICT: "1" }, platform), /Missing .* for nvidia\/etchash$/);
    }

    exists.mock.resetCalls();
    const explicitLoad = loadPolicy(), explicitBase = { MOM_GPU_BACKEND: "nvidia", MOM_NATIVE_PATH: "/explicit/mom.node" };
    assert.deepEqual(explicitLoad.policy.workerEnv("etchash", {
      ...explicitBase, MOM_NVIDIA_COMPUTE_CAPABILITY: "75", MOM_NATIVE_PATH_LAUNCHER_DEFAULT: "/launcher/default/mom.node", MOM_COMPILER_POLICY_STRICT: "1",
    }, "linux"), {});
    assert.deepEqual(explicitLoad.policy.workerEnv("etchash", { ...explicitBase, MOM_GPU_INDEX: "2" }, "linux"), { CUDA_VISIBLE_DEVICES: "2", MOM_GPU_INDEX: "0" });
    assert.throws(() => explicitLoad.policy.workerEnv("etchash", { ...explicitBase, MOM_GPU_INDEX: "0", CUDA_VISIBLE_DEVICES: "" }, "linux"), /cannot safely select within inherited/);
    assert.ok(exists.mock.callCount() === 0 && explicitLoad.calls.length === 0);
  });

  test("XelisHashV3 and configured NVIDIA algorithms keep legacy and modern compiler routing across SMs", (t) => {
    const xelisPolicy = loadPolicy().policy, xelisRoot = fixtureTree(t, "mom-nvidia-xelis-", [ "acpp-cuda/mom.node", "dpcpp/mom.node" ]);
    for (const platform of PLATFORMS) {
      const baseline = xelisPolicy.selection("xelishashv3", "nvidia", platform, null);
      assert.ok(baseline);
      for (const sm of [ 50, 70, 75, 80, 120 ]) {
        const selected = xelisPolicy.selection("xelishashv3", "nvidia", platform, sm), expectedCompiler = sm < 80 ? "acpp-cuda" : baseline.key;
        assert.ok(selected?.key === expectedCompiler && selected?.backend === baseline.backend);
        assertProperties(xelisPolicy.workerEnv("xelishashv3", nvidiaEnv(xelisRoot, sm), platform, "sycl-native"),
          { MOM_SYCL_COMPILER: expectedCompiler, MOM_XELISHASHV3_SYCL_NATIVE: "1" });
      }
    }

    const { policy, calls } = loadPolicy(), config = policy.parse();
    const algorithms = [ ...new Set(config.policies.filter(({ gpu }) => gpu === "nvidia").flatMap(({ overrides }) => Object.keys(overrides))) ].sort();
    const root = fixtureTree(t, "mom-nvidia-routing-", Object.values(config.artifacts).flatMap((a) => [ a.linux, a.win32 ]));
    for (const platform of PLATFORMS) {
      for (const algo of algorithms) {
        const baseline = policy.selection(algo, "nvidia", platform, null);
        assert.ok(baseline);
        for (const sm of [ ...scalarSms, ...packedSms, 80, 89, 120 ]) {
          const env = nvidiaEnv(root, sm), selected = policy.selection(algo, "nvidia", platform, sm), worker = policy.workerEnv(algo, env, platform);
          const compiler = sm < 80 ? "acpp-cuda" : baseline.key;
          assert.ok(selected?.key === compiler && worker["MOM_SYCL_COMPILER"] === compiler);
          if (sm < 80) {
            assert.equal(policy.workerEnv(algo, env, platform, "sycl-native")["MOM_SYCL_COMPILER"], "acpp-cuda");
            assert.ok(worker["MOM_NATIVE_PATH"] && !/dpcpp/.test(worker["MOM_NATIVE_PATH"]));
          } else {
            const deviceChoice = platform === "linux" && algo === "pearlhash" && sm === 89;
            assert.ok(selected?.backend === (deviceChoice ? "auto" : baseline.backend) && selected?.addon === baseline.addon);
          }
        }
      }
    }
    assert.ok(algorithms.length > 0 && calls.length === 1);
  });
});
