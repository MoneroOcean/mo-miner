// Native-release link boundary for optional loaders retained inside static vendor archives.
// Production only opens system GPU drivers. An explicit portable-CPU test opt-in permits one
// exact OS-registered Intel CPU ICD path; installed SDKs/plugins remain rejected by default.
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace { thread_local bool deniedLibrary = false; }

// Intel's explicitly installed CPU-only OpenCL test ICD is not a GPU driver. Keep it out
// of the production allowlist; the exact package-owned registry path is opt-in for CI only.
static const char* portableCpuOpenclDriver(const char* name) {
  const char* enabled = std::getenv("MOM_REQUIRE_PORTABLE_CPU_TESTS");
  if (!enabled || std::strcmp(enabled, "1") != 0 || !name) return nullptr;
  static constexpr char path[] = "/opt/intel/oneapi/redist/lib/libintelocl.so";
  return std::strcmp(name, path) == 0 ? name : nullptr;
}

// System GPU drivers are admitted by vendor name family only, never as arbitrary files, plugins or SDKs: "<prefix>.so"
// (a numbered family carries a digit run after the prefix, as Intel's legacyN splits do) followed by optional ".N"
// groups of one to nine digits, so "libcuda.so", "libcuda.so.1" and a future "libcuda.so.2" all qualify. `icd` families
// may also arrive as absolute paths from the OpenCL ICD registry, under the OS library roots. The `wsl` family is WSL2's
// DXG thunk, which the bundled ROCr loads instead of the KFD interface; it is admitted only when ROCr was asked for DXG
// (HSA_ENABLE_DXG_DETECTION=1, from a WSL ROCm image or helper/gpu-detect.js) on a WSL device node, so never on native
// Linux. helper/gpu-detect.js mirrors this table and driverRoots; tests/compiler-policy.js keeps them equal.
enum class DriverKind { soname, icd, wsl };
struct DriverFamily {
  const char* prefix;
  bool numbered;
  DriverKind kind;
};
static const DriverFamily driverFamilies[] = {{"libcuda", false, DriverKind::soname},
                                              {"libnvidia-ptxjitcompiler", false, DriverKind::soname},
                                              {"libnvidia-ml", false, DriverKind::soname},
                                              {"libze_intel_gpu", false, DriverKind::soname},
                                              {"libze_intel_gpu_legacy", true, DriverKind::soname},
                                              {"libigdrcl", false, DriverKind::icd},
                                              {"libigdrcl_legacy", true, DriverKind::icd},
                                              {"libamdocl64", false, DriverKind::icd},
                                              {"libnvidia-opencl", false, DriverKind::icd},
                                              {"libRusticlOpenCL", false, DriverKind::icd},
                                              {"librocdxg", false, DriverKind::wsl}};

// Where a driver is searched when the system loader does not find the requested name, in order. In "/opt/rocm-*/lib"
// the star is a digit-dot version (newest first); a whole "*" component is any driver-store package directory.
static const char* const driverRoots[] = {"/opt/rocm-wsl/lib",
                                          "/opt/rocm-host/lib",
                                          "/opt/rocm/lib",
                                          "/opt/rocm-*/lib",
                                          "/usr/lib/wsl/lib",
                                          "/usr/lib/wsl/drivers/*",
                                          "/usr/local/nvidia/lib64",
                                          "/usr/lib/x86_64-linux-gnu",
                                          "/lib/x86_64-linux-gnu",
                                          "/usr/lib64",
                                          "/usr/lib"};

// One to nine digits; returns the end, or null.
static const char* digitRun(const char* p) {
  const char* const start = p;
  while (*p >= '0' && *p <= '9' && p - start < 10) ++p;
  return p == start || p - start > 9 ? nullptr : p;
}
// A complete version text: "" or ".N" groups (`dotted`), or "N" followed by ".N" groups (a directory version).
static bool versionText(const char* p, const bool dotted) {
  if (!dotted && !*p) return false;
  for (bool first = true; *p; first = false) {
    if ((dotted || !first) && *p++ != '.') return false;
    if (!(p = digitRun(p))) return false;
  }
  return true;
}
static const DriverFamily* driverFamily(const char* base) {
  for (const DriverFamily& family : driverFamilies) {
    const std::size_t length = std::strlen(family.prefix);
    if (std::strncmp(base, family.prefix, length) != 0) continue;
    const char* p = base + length;
    if (family.numbered && !(p = digitRun(p))) continue;
    if (std::strncmp(p, ".so", 3) == 0 && versionText(p + 3, true)) return &family;
  }
  return nullptr;
}
// Order two names of one family (or two directory versions) by their digit runs, numerically.
static int versionCompare(const char* a, const char* b) {
  while (*a && *b) {
    if (*a >= '0' && *a <= '9' && *b >= '0' && *b <= '9') {
      char* endA;
      char* endB;
      const unsigned long x = std::strtoul(a, &endA, 10), y = std::strtoul(b, &endB, 10);
      if (x != y) return x < y ? -1 : 1;
      a = endA, b = endB;
    } else if (*a != *b) return *a < *b ? -1 : 1;
    else ++a, ++b;
  }
  return *a ? 1 : *b ? -1 : 0;
}

static bool wslDxgRequested() {
  const char* dxg = std::getenv("HSA_ENABLE_DXG_DETECTION");
  return dxg && std::strcmp(dxg, "1") == 0 && access("/dev/dxg", F_OK) == 0;
}

// Expand one root into its directories (a wildcard component listed newest first). Heap storage avoids multi-KiB
// stack buffers in dlopen. Every match is kept, as helper/gpu-detect.js does: a cap taken in readdir order would drop
// arbitrary versions, and a WSL driver store keeps one directory per installed driver.
static constexpr std::size_t rootDirectoryLength = 256;
static std::vector<std::string> rootDirectories(const char* root) {
  std::vector<std::string> out;
  const char* const star = std::strchr(root, '*');
  if (!star) {
    if (std::strlen(root) < rootDirectoryLength) out.emplace_back(root);
    return out;
  }
  const char* slash = star;
  while (slash > root && *slash != '/') --slash;
  const std::string parent(root, slash), prefix(slash + 1, star);
  if (DIR* dir = opendir(parent.c_str())) {
    while (const dirent* entry = readdir(dir)) {
      const char* rest = entry->d_name;
      if (entry->d_name[0] == '.' || std::strncmp(rest, prefix.c_str(), prefix.size()) != 0) continue;
      rest += prefix.size();
      // "rocm-*" names a version; a bare "*" any package directory (no further checks are needed for a single name).
      if (!prefix.empty() && !versionText(rest, false)) continue;
      std::string expanded = parent + "/" + entry->d_name + (star + 1);
      if (expanded.size() < rootDirectoryLength) out.push_back(std::move(expanded));
    }
    closedir(dir);
  }
  for (std::size_t i = 1; i < out.size(); ++i) // newest first
    for (std::size_t j = i; j > 0 && versionCompare(out[j].c_str(), out[j - 1].c_str()) > 0; --j)
      std::swap(out[j], out[j - 1]);
  return out;
}

// In one directory: the requested name itself, else the newest member of its family.
static bool driverInDirectory(const char* directory, const char* requested, const DriverFamily* family, char* path) {
  if (std::snprintf(path, PATH_MAX, "%s/%s", directory, requested) < PATH_MAX && access(path, R_OK) == 0) return true;
  DIR* dir = opendir(directory);
  if (!dir) return false;
  std::string best;
  while (const dirent* entry = readdir(dir))
    if (driverFamily(entry->d_name) == family && (best.empty() || versionCompare(entry->d_name, best.c_str()) > 0))
      best = entry->d_name;
  closedir(dir);
  return !best.empty() && std::snprintf(path, PATH_MAX, "%s/%s", directory, best.c_str()) < PATH_MAX &&
         access(path, R_OK) == 0;
}

extern "C" void* __real_dlopen(const char* name, int flags);
// Load a family member: the system loader with the requested name (as for any SONAME), then with the unversioned name,
// then the fixed roots. Another file than the one requested can differ in ABI, so it is reported once per load.
static void* openDriver(const char* name, const DriverFamily* family, const int flags) {
  if (void* const loaded = __real_dlopen(name, flags)) return loaded;
  const char* const versions = std::strstr(name, ".so") + 3;
  if (*versions) {
    const std::string bare(name, versions);
    if (void* const loaded = __real_dlopen(bare.c_str(), flags)) {
      std::fprintf(stderr, "MoM: loaded driver %s (requested %s)\n", bare.c_str(), name);
      return loaded;
    }
  }
  std::vector<char> path(PATH_MAX);
  for (const char* root : driverRoots) {
    for (const std::string& directory : rootDirectories(root)) {
      if (!driverInDirectory(directory.c_str(), name, family, path.data())) continue;
      if (std::strcmp(std::strrchr(path.data(), '/') + 1, name) != 0)
        std::fprintf(stderr, "MoM: loaded driver %s (requested %s)\n", path.data(), name);
      return __real_dlopen(path.data(), flags);
    }
  }
  return nullptr;
}

// An absolute caller path is admitted only without traversal or control characters, for `icd` families under the OS
// library roots (Intel's registry names a distro-specific path) and for the `wsl` family in its search roots.
static bool admittedPath(const char* name, const DriverKind kind) {
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(name); *p; ++p)
    if (*p < 32 || *p == 127 || *p == '\\') return false;
  for (const char* part = name + 1; *part;) {
    const char* end = std::strchr(part, '/');
    if (!end) break;
    const auto size = end - part;
    if (size == 0 || (size == 1 && part[0] == '.') || (size == 2 && part[0] == '.' && part[1] == '.')) return false;
    part = end + 1;
  }
  const std::string directory(name, std::strrchr(name, '/'));
  if (kind == DriverKind::icd) {
    for (const char* root : {"/usr/lib/", "/usr/lib64/", "/lib/", "/lib64/"})
      if ((directory + "/").compare(0, std::strlen(root), root) == 0) return true;
    return false;
  }
  if (kind != DriverKind::wsl) return false;
  for (const char* root : driverRoots)
    for (const std::string& candidate : rootDirectories(root))
      if (directory == candidate) return true;
  return false;
}

// The admitted family of a requested driver, or null.
static const DriverFamily* admittedDriver(const char* name) {
  if (!name) return nullptr;
  const char* const slash = std::strrchr(name, '/');
  const DriverFamily* const family = driverFamily(slash ? slash + 1 : name);
  if (!family || (family->kind == DriverKind::wsl && !wslDxgRequested())) return nullptr;
  return !slash || (name[0] == '/' && admittedPath(name, family->kind)) ? family : nullptr;
}

extern "C" char* __real_dlerror();
// Report a refused dlopen once. The refusal cleared the loader's own error, so any error the
// loader holds now came from a later dl call (for example a failed dlsym) and is the newer one.
extern "C" char* __wrap_dlerror() {
  char* const loaderError = __real_dlerror();
  if (!deniedLibrary) return loaderError;
  deniedLibrary = false;
  if (loaderError) return loaderError;
  static thread_local char message[] = "MoM: application library loading is disabled";
  return message;
}
extern "C" void* __wrap_dlopen(const char* name, int flags) {
  deniedLibrary = false;
  if (const char* cpuDriver = portableCpuOpenclDriver(name)) return __real_dlopen(cpuDriver, flags);
  // A null name resolves this executable's own symbols; it loads no external component.
  if (!name) return __real_dlopen(name, flags);
  if (const DriverFamily* family = admittedDriver(name))
    return name[0] == '/' ? __real_dlopen(name, flags) : openDriver(name, family, flags);
  // Match dlopen's failure contract without opening any rejected path. Vendor loaders can
  // consume dlerror() unconditionally; a bare null return would make diagnostics crash.
  (void)__real_dlerror();
  deniedLibrary = true;
  return nullptr;
}
extern "C" void* __real_dlsym(void* handle, const char* symbol);
extern "C" void* __real_dlvsym(void* handle, const char* symbol, const char* version);
// Every glibc dl call replaces the pending error state; a later symbol lookup supersedes a refused
// dlopen, so its success must not leave the refusal for dlerror() to report.
extern "C" void* __wrap_dlsym(void* handle, const char* symbol) {
  deniedLibrary = false;
  return __real_dlsym(handle, symbol);
}
extern "C" void* __wrap_dlvsym(void* handle, const char* symbol, const char* version) {
  deniedLibrary = false;
  return __real_dlvsym(handle, symbol, version);
}
