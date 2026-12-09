// Exercise the driver-family loader boundary's matcher, version order and per-directory search. No real loader is
// involved: every __real_* entry fails, so nothing is ever opened.
#include "../../runtime/driver-library.cpp"

#include <cstdio>

extern "C" void* __real_dlopen(const char*, int) { return nullptr; }
extern "C" char* __real_dlerror() { return nullptr; }
extern "C" void* __real_dlsym(void*, const char*) { return nullptr; }
extern "C" void* __real_dlvsym(void*, const char*, const char*) { return nullptr; }

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "match") {
    for (int i = 2; i < argc; ++i) {
      const DriverFamily* family = driverFamily(argv[i]);
      std::printf("%s\n", family ? family->prefix : "-");
    }
    return 0;
  }
  if (mode == "compare" && argc == 4) return std::printf("%d\n", versionCompare(argv[2], argv[3])) < 0;
  if (mode == "pick" && argc == 4) {
    char path[PATH_MAX];
    const DriverFamily* family = driverFamily(argv[3]);
    return std::printf("%s\n", family && driverInDirectory(argv[2], argv[3], family, path) ? path : "-") < 0;
  }
  return 2;
}
