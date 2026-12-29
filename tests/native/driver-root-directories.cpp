// A wildcard driver root lists every matching directory, newest version first. A WSL driver store keeps one
// directory per installed driver, so a long-lived host can hold more than any small fixed count.
#include "../../runtime/driver-library.cpp"

#include <cassert>
#include <cstdio>
#include <sys/stat.h>

int main(int argc, char** argv) {
  assert(argc == 2);
  const std::string parent = argv[1];
  for (int version = 1; version <= 20; ++version) {
    const std::string directory = parent + "/rocm-" + std::to_string(version) + ".0";
    if (mkdir(directory.c_str(), 0755) != 0) return 2;
  }
  const std::vector<std::string> listed = rootDirectories((parent + "/rocm-*/lib").c_str());
  if (listed.size() != 20) {
    std::fprintf(stderr, "listed %zu of 20 directories\n", listed.size());
    return 1;
  }
  for (int i = 0; i < 20; ++i)
    if (listed[i] != parent + "/rocm-" + std::to_string(20 - i) + ".0/lib") {
      std::fprintf(stderr, "position %d is %s\n", i, listed[i].c_str());
      return 1;
    }
  return 0;
}
