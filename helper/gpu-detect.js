"use strict";

// Single-vendor GPU backend detection for launches without a release shell launcher (the packed
// standalone executables). The launchers' rule is kept: a mixed-vendor host stays unselected.

const fs = require("node:fs");
const path = require("node:path");

/** @typedef {{vendor: number, device: number, bus: number}} DisplayAdapter */

// PCI display adapters: Linux sysfs, or the Windows standalone executable's SetupAPI query. Other
// Windows launches (source packages) are selected by their mom.cmd launcher instead.
/** @param {string} [root] @returns {DisplayAdapter[]} */
function displayAdapters(root = "/sys/bus/pci/devices") {
  if (process.platform === "win32") {
    const values = globalThis.__momNativeCore?.displayAdapters?.();
    return Array.isArray(values) ? values : [];
  }
  let names;
  try { names = fs.readdirSync(root); } catch { return []; }
  /** @type {DisplayAdapter[]} */
  const adapters = [];
  for (const name of names) {
    /** @param {string} file */
    const read = (file) => {
      try { return fs.readFileSync(path.join(root, name, file), "utf8").trim(); } catch { return ""; }
    };
    if (!read("class").startsWith("0x03")) { continue; }
    const bus = /^[0-9a-f]{4,}:([0-9a-f]{2}):/i.exec(name);
    adapters.push({ vendor: parseInt(read("vendor"), 16), device: parseInt(read("device"), 16),
      bus: bus ? parseInt(bus[1] ?? "", 16) : NaN });
  }
  return adapters;
}

// Display-only consoles never compete as a compute backend: QEMU Cirrus/std VGA/QXL/virtio-gpu and
// VMware SVGA by device, ASPEED and Matrox server BMCs by vendor. Microsoft (0x1414) makes no GPU: its
// functions are Hyper-V video and the WSL2/GPU-PV 3D-controller placeholder that stands in for each
// host GPU, whatever that GPU's vendor (measured on a WSL2 rental node: two 1414:008e functions, RX 7800 XT + iGPU).
const consoleDevices = new Set([ 0x101300b8, 0x12341111, 0x1b360100, 0x1af41050, 0x15ad0405 ]);
const consoleVendors = new Set([ 0x1a03, 0x102b, 0x1414 ]);

// Intel counts only with a discrete card (off PCI bus 0, where Intel iGPUs sit): the intel backend
// excludes integrated GPUs, so an iGPU-only host stays unselected and keeps mining on its iGPU.
// An unreadable vendor counts as an unknown GPU, which can only make the host look mixed.
// System GPU driver identities by name family, and the fixed roots searched for them: the same table and roots as
// runtime/driver-library.cpp's loader boundary (tests/compiler-policy.js keeps them equal). A name is "<prefix>.so"
// (numbered families carry a digit run after the prefix) followed by optional ".N" groups of one to nine digits. In
// "/opt/rocm-*/lib" the star is a digit-dot version; a whole "*" component is any driver-store package directory.
/** @typedef {{prefix: string, numbered: boolean, kind: "soname" | "icd" | "wsl"}} DriverFamily */
/** @typedef {{exists: (file: string) => boolean, list: (directory: string) => string[]}} DriverFs */
/** @type {readonly DriverFamily[]} */
const driverFamilies = Object.freeze([
  { prefix: "libcuda", numbered: false, kind: "soname" },
  { prefix: "libnvidia-ptxjitcompiler", numbered: false, kind: "soname" },
  { prefix: "libnvidia-ml", numbered: false, kind: "soname" },
  { prefix: "libze_intel_gpu", numbered: false, kind: "soname" },
  { prefix: "libze_intel_gpu_legacy", numbered: true, kind: "soname" },
  { prefix: "libigdrcl", numbered: false, kind: "icd" },
  { prefix: "libigdrcl_legacy", numbered: true, kind: "icd" },
  { prefix: "libamdocl64", numbered: false, kind: "icd" },
  { prefix: "libnvidia-opencl", numbered: false, kind: "icd" },
  { prefix: "libRusticlOpenCL", numbered: false, kind: "icd" },
  { prefix: "librocdxg", numbered: false, kind: "wsl" },
]);
const driverRoots = Object.freeze([ "/opt/rocm-wsl/lib", "/opt/rocm-host/lib", "/opt/rocm/lib", "/opt/rocm-*/lib",
  "/usr/lib/wsl/lib", "/usr/lib/wsl/drivers/*", "/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu",
  "/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib" ]);
const versionGroups = /^(?:\.\d{1,9})*$/;

/** @param {string} name @returns {DriverFamily | undefined} */
function driverFamily(name) {
  return driverFamilies.find(({ prefix, numbered }) => {
    if (!name.startsWith(prefix)) { return false; }
    let rest = name.slice(prefix.length);
    if (numbered) {
      const digits = /^\d{1,9}/.exec(rest);
      if (!digits) { return false; }
      rest = rest.slice(digits[0].length);
    }
    return rest.startsWith(".so") && versionGroups.test(rest.slice(3));
  });
}

/** @type {DriverFs} */
const systemFs = {
  exists: fs.existsSync,
  list: (directory) => { try { return fs.readdirSync(directory); } catch { return []; } },
};

/** @param {string} root @param {DriverFs} fsys @returns {string[]} */
function rootDirectories(root, fsys) {
  const star = root.indexOf("*");
  if (star < 0) { return [ root ]; }
  const slash = root.lastIndexOf("/", star), parent = root.slice(0, slash), prefix = root.slice(slash + 1, star);
  return fsys.list(parent).filter((entry) => !entry.startsWith(".") && entry.startsWith(prefix) &&
    (!prefix || /^\d{1,9}(?:\.\d{1,9})*$/.test(entry.slice(prefix.length))))
    .map((entry) => `${parent}/${entry}${root.slice(star + 1)}`);
}

// Whether a directory is one of the driver roots, by pattern alone (the release audit has no filesystem to scan).
/** @param {string} directory */
function isDriverRoot(directory) {
  return driverRoots.some((root) => {
    const star = root.indexOf("*");
    if (star < 0) { return directory === root; }
    const slash = root.lastIndexOf("/", star), head = root.slice(0, star), tail = root.slice(star + 1);
    if (!directory.startsWith(head) || !directory.endsWith(tail) || directory.length < head.length + tail.length + 1) {
      return false;
    }
    const entry = directory.slice(head.length, directory.length - tail.length);
    return star === slash + 1 ? /^[^./][^/]*$/.test(entry) : /^\d{1,9}(?:\.\d{1,9})*$/.test(entry);
  });
}

/** @param {string} prefix @param {DriverFs} fsys */
function hasDriver(prefix, fsys) {
  return driverRoots.some((root) => rootDirectories(root, fsys).some((directory) =>
    fsys.list(directory).some((name) => driverFamily(name)?.prefix === prefix)));
}

// WSL2 lists no vendor PCI GPU (only the Microsoft placeholders above): its GPU is the /dev/dxg
// paravirtual device, and the vendor follows from the driver stack mapped in: AMD's DXG thunk
// (librocdxg family) or NVIDIA's libcuda (a WSL distribution's /usr/lib/wsl/lib, the driver store, or
// the system library directory where the NVIDIA container runtime copies it, as on a WSL2 rental node).
// HSA_ENABLE_DXG_DETECTION=1 explicitly asks for the AMD path (ROCm before 7.13 needs it; newer installs
// may leave it unset). Both stacks without that request is a mixed host and stays unselected. Native
// Linux has no /dev/dxg, so this never applies there.
/** @param {NodeJS.ProcessEnv} [env] @param {DriverFs} [fsys] @returns {string} */
function wslGpuBackend(env = process.env, fsys = systemFs) {
  if (process.platform !== "linux" || !fsys.exists("/dev/dxg")) { return ""; }
  const amd = hasDriver("librocdxg", fsys), nvidia = hasDriver("libcuda", fsys);
  if (amd !== nvidia) { return amd ? "amd" : "nvidia"; }
  return env["HSA_ENABLE_DXG_DETECTION"] === "1" ? "amd" : "";
}

// The bundled ROCr probes /dev/dxg only when asked. Ask for it whenever AMD runs on a WSL2 host whose
// thunk is installed, so an install that no longer sets the variable still finds its GPU. An explicit
// value, including "0", is the user's choice and stays.
/** @param {NodeJS.ProcessEnv} env @param {DriverFs} [fsys] */
function requestWslRocdxg(env, fsys = systemFs) {
  if (process.platform !== "linux" || (env["MOM_GPU_BACKEND"] || "").toLowerCase() !== "amd" ||
      env["HSA_ENABLE_DXG_DETECTION"] !== undefined || !fsys.exists("/dev/dxg")) { return; }
  if (hasDriver("librocdxg", fsys)) { env["HSA_ENABLE_DXG_DETECTION"] = "1"; }
}

// A host with no compute adapter on PCI falls back to the WSL device, if any.
/** @param {DisplayAdapter[]} [adapters] @param {string} [wsl] @returns {string} */
function detectGpuBackend(adapters = displayAdapters(), wsl = wslGpuBackend()) {
  const vendors = new Set();
  let intelDiscrete = false;
  for (const { vendor, device, bus } of adapters) {
    if (consoleVendors.has(vendor) || consoleDevices.has(vendor * 0x10000 + device)) { continue; }
    vendors.add(vendor === 0x8086 ? "intel" : vendor === 0x10de ? "nvidia" : vendor === 0x1002 ? "amd" : "opencl");
    if (vendor === 0x8086 && Number.isInteger(bus) && bus > 0) { intelDiscrete = true; }
  }
  if (vendors.size === 0) { return wsl; }
  const [ only ] = vendors;
  return vendors.size === 1 && (only !== "intel" || intelDiscrete) ? only : "";
}

module.exports = { displayAdapters, detectGpuBackend, driverFamilies, driverFamily, driverRoots, isDriverRoot,
  requestWslRocdxg, wslGpuBackend };
