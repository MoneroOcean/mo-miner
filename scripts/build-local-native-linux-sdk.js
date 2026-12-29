"use strict";

// Compose the maintained Linux SDK producers into the source-composed release descriptor.
const fs = require("node:fs"), path = require("node:path"), { isDeepStrictEqual } = require("node:util");
const local = require("./build-local-native-sdk"), dpcpp = require("./build-local-native-dpcpp-sdk"),
  rocm = require("./build-local-native-rocm-sdk"), cuda = require("./build-local-native-cuda-images"),
  acpp = require("./build-local-native-acpp-sdk"),
  { linuxNativeSdkDescriptorConfig, linuxNativeSdkLldPath } = require("./native-ci-linux-sources"),
  { nativeSdkConfig, nativeSdkLinkInputs } = require("./build-native-release"),
  { checkNativeNoticeReview, reviewedBuildNode } = require("./check-native-notices"),
  { buildScopes, hasBuildScope, existingEntry, writeJsonExclusive, checkBuild, isSha256, canonicalFile,
    runCliMain } = require("./build-source-inputs");

const repo = fs.realpathSync(path.resolve(__dirname, ".."));

/** Resolve small, read-only host prerequisites without creating the workspace or acquiring SDK inputs.
 * Check only the fixed ROCm Python executable here; full host-tool, Python-module, and static-archive
 * admission is deferred until LLVM has been produced inside the outer entry's verified memory scope.
 * @param {{environment?:NodeJS.ProcessEnv,tools?:ReturnType<typeof local.localTools>,resolveTools?:typeof local.localTools,
 * supportTools?:ReturnType<typeof local.localSupportTools>,resolveSupportTools?:typeof local.localSupportTools,
 * installedRoots?:{dpcpp:string,cuda:string},
 * pythonFilesystem?:Pick<typeof fs,"statSync"|"accessSync">,
 * nodeVersion?:string,resolveLinker?:typeof linuxNativeSdkLldPath,
 * linker?:string,checkNotices?:typeof checkNativeNoticeReview}} [dependencies] */
function preflightLocalLinuxSdk(dependencies = {}) {
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local native Linux SDK requires Linux x64"); }
  const nodeVersion = dependencies.nodeVersion || process.version, expectedNode = reviewedBuildNode();
  if (nodeVersion !== expectedNode) { throw new Error(`Local native Linux SDK requires pinned Node.js ${expectedNode}; current runtime is ${nodeVersion}`); }
  const environment = { ...(dependencies.environment || process.env), MOM_AOT_BUILD_ONLY: "1" },
    tools = dependencies.tools || (dependencies.resolveTools || local.localTools)(environment),
    supportTools = dependencies.supportTools || (dependencies.resolveSupportTools || local.localSupportTools)(),
    installedRoots = local.localDpcppCudaRoots(dependencies.installedRoots);

  // These small queries fail before any source archive, workspace, or SDK build is started.
  checkExecutableFiles([ "/usr/bin/python3.12" ], "Pinned ROCm host Python 3.12 is missing or not executable: ", dependencies.pythonFilesystem);
  checkExecutableFiles([ "/usr/bin/dpkg-deb", "/usr/bin/meson" ], "Native Linux SDK prerequisite is missing or not executable: ", dependencies.pythonFilesystem);
  const linker = dependencies.linker || (dependencies.resolveLinker || linuxNativeSdkLldPath)(tools.cxx),
    noticeReview = (dependencies.checkNotices || checkNativeNoticeReview)();
  checkBuild(isSha256(noticeReview?.notice?.sha256 || ""), "Reviewed native notice input is incomplete");
  return { environment, tools, supportTools, installedRoots, linker, noticeReview };
}

/** Fail fast if a required fixed host executable is absent or non-executable.
 * @param {string[]} files @param {string} prefix @param {Pick<typeof fs,"statSync"|"accessSync">} [fileSystem] */
function checkExecutableFiles(files, prefix, fileSystem = fs) {
  for (const file of files) {
    try {
      if (!fileSystem.statSync(file).isFile()) { throw new Error("not a file"); }
      fileSystem.accessSync(file, fs.constants.X_OK);
    } catch (error) { throw new Error(prefix + file, { cause: error }); }
  }
}

/** Preserve an admitted descriptor; never replace an unknown or changed one.
 * @param {string} file @param {unknown} config */
function writeOrVerifyDescriptor(file, config) {
  if (existingEntry(file)) {
    try {
      canonicalFile(file, "Local Linux SDK descriptor", { singleLink: true });
      checkBuild(isDeepStrictEqual(JSON.parse(fs.readFileSync(file, "utf8")), config), "changed");
    } catch (cause) {
      throw new Error("Local Linux SDK descriptor exists with different or aliased content; preserve it for diagnosis", { cause });
    }
    return;
  }
  writeJsonExclusive(file, config, 0o600);
}

/** Build the common local source/tool prerequisites for Linux or Windows assembly.
 * Windows shares the host tools and compiler inputs, then builds its own target runtime.
 * Whole-command entrypoints provide the verified aggregate MOM_BUILD_JOBS-sized no-swap scope; standalone producers enforce their own.
 * @param {{workspace?:string,linuxDpcpp?:boolean}} [options]
 * @param {{environment?:NodeJS.ProcessEnv,tools?:ReturnType<typeof local.localTools>,resolveTools?:typeof local.localTools,
 * supportTools?:ReturnType<typeof local.localSupportTools>,resolveSupportTools?:typeof local.localSupportTools,
 * installedRoots?:{dpcpp:string,cuda:string},nodeVersion?:string,run?:typeof local.runCommand,preflight?:typeof preflightLocalLinuxSdk,
 * pythonFilesystem?:Pick<typeof fs,"statSync"|"accessSync">,
 * builders?:{source?:typeof local.buildLocalNativeSdk,support?:typeof local.buildLocalNativeSupportSdk,
 * compilerInputs?:typeof local.buildLocalCompilerInputs,dpcppSdk?:typeof dpcpp.buildLocalLinuxDpcppSdk,
 * rocmSdk?:typeof rocm.buildLocalLinuxRocmSdk,cudaImages?:typeof cuda.buildLocalCudaImages,
 * acppSdk?:typeof acpp.buildLocalLinuxAcppSdk},resolveLinker?:typeof linuxNativeSdkLldPath,linker?:string,
 * checkNotices?:typeof checkNativeNoticeReview,admitConfig?:typeof nativeSdkConfig,admitLinkInputs?:typeof nativeSdkLinkInputs,
 * preflightRocmHost?:(context:ReturnType<typeof rocm.localRocmSdkContext>,tools:{cc:string,cxx:string,cmake:string},
 * environment:NodeJS.ProcessEnv)=>unknown,defaultWorkspace?:typeof local.defaultWorkspace,
 * ensureSysroot?:typeof local.ensureLocalLinuxSysroot}} [dependencies] */
function buildLocalNativePrerequisites(options = {}, dependencies = {}) {
  checkBuild(options.linuxDpcpp === undefined || typeof options.linuxDpcpp === "boolean",
    "Local Linux DPC++ selection must be boolean");
  if (process.platform !== "linux" || process.arch !== "x64") { throw new Error("Local native Linux SDK requires Linux x64"); }
  const ready = (dependencies.preflight || preflightLocalLinuxSdk)(dependencies),
    workspace = options.workspace || (dependencies.defaultWorkspace || local.defaultWorkspace)(),
    root = local.admitWorkspace(workspace, repo), paths = local.supportPaths(root), builders = dependencies.builders || {},
    run = dependencies.run,
    // Every producer below compiles and links against the pinned glibc sysroot selected here.
    environment = (dependencies.ensureSysroot || local.ensureLocalLinuxSysroot)(root, ready.environment),
    common = { tools: ready.tools, environment, installedRoots: ready.installedRoots,
      ...(run ? { run } : {}), ...(dependencies.resolveTools ? { resolveTools: dependencies.resolveTools } : {}) },
    source = (builders.source || local.buildLocalNativeSdk)({ workspace: root }, common);
  checkBuild(source.workspace === root && local.matchesSourcePaths(source, paths),
    "Source LLVM stage returned paths outside the admitted workspace");

  const rocmInput = rocm.localRocmSdkContextFromWorkspace(root), rocmContext = rocm.localRocmSdkContext(rocmInput),
    rocmTools = { cc: ready.tools.cc, cxx: ready.tools.cxx, cmake: ready.tools.cmake };
  // This host-runtime audit resolves Python/modules and pinned static archives; keep it inside
  // the whole-graph scope established by the outer entry rather than the light pre-workspace check.
  const preflightRocmHost = dependencies.preflightRocmHost ||
    ((context, tools, environment) => rocm.localRocmHostInputs(context, tools, environment));
  preflightRocmHost(rocmContext, rocmTools, environment);

  const compilerInputs = (builders.compilerInputs || local.buildLocalCompilerInputs)(source, common);
  local.admitCompilerContext(source, compilerInputs, "compiler input",
    "Local compiler inputs were not admitted at their stable workspace paths");

  const support = (builders.support || local.buildLocalNativeSupportSdk)(source, { ...common, supportTools: ready.supportTools });
  checkBuild(support.workspace === root && support.hermesSdk === paths.hermesSdk && support.ioSdk === paths.ioSdk &&
    support.opensslSdk === paths.opensslSdk && support.zstdSdk === paths.zstdSdk &&
    support.openmpSdk === paths.openmpSdk,
  "Static support SDK stage returned paths outside the admitted workspace");

  let dpcppSdk;
  if (options.linuxDpcpp) {
    const expected = dpcpp.localDpcppSdkPaths(root);
    dpcppSdk = (builders.dpcppSdk || dpcpp.buildLocalLinuxDpcppSdk)({ source, inputs: compilerInputs }, common);
    checkBuild(dpcppSdk?.workspace === root && dpcppSdk.staticDpcppSdk === expected.staticOutput &&
      dpcppSdk.staticComponent === expected.staticComponent && typeof dpcppSdk.reused === "boolean" &&
      hasBuildScope(dpcppSdk, buildScopes.buildOnly),
    "Linux static DPC++ SDK did not return the admitted workspace component");
  }

  const rocmSdk = (builders.rocmSdk || rocm.buildLocalLinuxRocmSdk)(rocmInput, common),
    expectedRocm = rocm.rocmSdkResult(rocmContext, rocmSdk.reused);
  if (!isDeepStrictEqual(rocmSdk, expectedRocm)) { throw new Error("ROCm SDK stage result differs from its public path schema"); }

  const cudaImages = (builders.cudaImages || cuda.buildLocalCudaImages)(root, common),
    imagePaths = cuda.localCudaImagePaths(root);
  checkBuild(cudaImages.handoffRoot === imagePaths.handoffRoot && cudaImages.image === path.join(imagePaths.handoffRoot, "cuda-images.inc"),
    "CUDA image stage did not return the admitted image handoff");

  const acppContext = acpp.localAcppSdkContextFromWorkspace(root, rocmSdk),
    acppSdk = (builders.acppSdk || acpp.buildLocalLinuxAcppSdk)(acppContext, common),
    acppPaths = acpp.localAcppSdkPaths(root);
  checkBuild(acppSdk.sdk === acppPaths.sdk && acppSdk.sources === acppPaths.preparedCheckout,
    "ACPP SDK stage did not return its admitted source and SDK paths");

  return { workspace: root, paths, tools: ready.tools, ready, common, source, compilerInputs, support,
    dpcppSdk, rocmSdk, cudaImages, acppSdk };
}

/** Compose the complete Linux release SDK using the shared local prerequisite sequence.
 * @param {{workspace?:string}} [options]
 * @param {Parameters<typeof buildLocalNativePrerequisites>[1]} [dependencies] */
function buildLocalLinuxSdk(options = {}, dependencies = {}) {
  const { workspace: root, paths, ready, source, compilerInputs, support, dpcppSdk, rocmSdk, cudaImages, acppSdk } =
      buildLocalNativePrerequisites({ ...options, linuxDpcpp: true }, dependencies),
    imagePaths = cuda.localCudaImagePaths(root), acppPaths = acpp.localAcppSdkPaths(root);
  if (!dpcppSdk) { throw new Error("Linux release assembly requires the static DPC++ SDK"); }
  const latestNotices = (dependencies.checkNotices || checkNativeNoticeReview)(), notices = {
      path: path.join(repo, "THIRD-PARTY-NOTICES.txt"), sha256: latestNotices.notice.sha256 },
    llvmInstalled = path.join(source.llvmSdk, "sdk"), state = {
      llvmSdk: llvmInstalled, images: { handoffRoot: imagePaths.handoffRoot },
      acppSdk: { sdkRoot: acppPaths.sdk }, acpp: { preparedCheckout: acppPaths.preparedCheckout },
      dpcpp: { dpcppRoot: compilerInputs.dpcppRoot, cudaRoot: compilerInputs.cudaRoot },
      dpcppStatic: dpcppSdk, hermes: { sdkRoot: paths.hermesSdk },
      rocm: { sdkRoot: rocmSdk.comgrSdk, runtimeOutput: rocmSdk.runtimeOutput },
      openmp: { sdkRoot: paths.openmpSdk }, zstd: { sdkRoot: paths.zstdSdk },
      opensslSdk: paths.opensslSdk, ioSdk: paths.ioSdk },
    config = { ...linuxNativeSdkDescriptorConfig(state, { cc: ready.tools.cc, cxx: ready.tools.cxx }, ready.linker), notices },
    admitted = (dependencies.admitConfig || nativeSdkConfig)(config, repo),
    linked = (dependencies.admitLinkInputs || nativeSdkLinkInputs)(admitted.sdk);
  checkBuild(Array.isArray(admitted.keys) && admitted.keys.length === Object.keys(config.gpu).length && linked && typeof linked === "object",
    "Public Linux native SDK configuration or link-input admission is incomplete");
  const configFile = path.join(root, "native-linux-sdk.json");
  writeOrVerifyDescriptor(configFile, config);
  return { workspace: root, configFile, tools: ready.tools, sdkPaths: {
    llvm: llvmInstalled, dpcpp: compilerInputs.dpcppRoot, cuda: compilerInputs.cudaRoot, cudaImages: cudaImages.image,
    staticDpcpp: dpcppSdk.staticDpcppSdk, staticDpcppComponent: dpcppSdk.staticComponent, acpp: acppSdk.sdk,
    hermes: support.hermesSdk, rocmComgr: rocmSdk.comgrSdk, rocmRuntime: rocmSdk.rocmSdk,
    io: support.ioSdk, openssl: support.opensslSdk, zstd: support.zstdSdk, openmp: support.openmpSdk },
  notices, profiles: admitted.keys.slice().sort(), ...buildScopes.buildOnly };
}

/** @param {string[]} argv */
function main(argv) {
  const workspace = local.workspaceOption(argv, "local Linux SDK",
    "Usage: node scripts/build-local-native-linux-sdk.js [--workspace /absolute/path]\n" +
    "Builds or re-admits the actual Linux source SDK graph and writes native-linux-sdk.json.\n" +
    "MOM_BUILD_JOBS (1..16, default 2) selects build parallelism and sizes the memory scope.\n" +
    "Does not build Core/GPU factories or create a release archive.");
  if (workspace === null) { return; }
  const result = buildLocalLinuxSdk(workspace ? { workspace } : {});
  console.log(`[native-sdk] Linux SDK descriptor admitted at ${result.configFile}; Core, GPU factories and release packaging were not run.`);
}

runCliMain(require.main === module, main);

module.exports = { preflightLocalLinuxSdk, buildLocalNativePrerequisites, buildLocalLinuxSdk, writeOrVerifyDescriptor, main };
