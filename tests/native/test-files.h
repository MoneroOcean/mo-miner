#pragma once

#include "test-common.h"
#include <chrono>
#include <filesystem>
#include <fstream>

namespace test {
struct TempDirectory {
  std::filesystem::path path;

  explicit TempDirectory(const std::string& prefix) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto base = std::filesystem::temp_directory_path();
    for (unsigned i = 0; i < 1000; ++i) {
      path = base / (prefix + std::to_string(stamp) + "-" + std::to_string(i));
      if (std::filesystem::create_directory(path)) return;
    }
    throw std::runtime_error("cannot create fixture directory");
  }

  TempDirectory(const TempDirectory&) = delete;
  TempDirectory& operator=(const TempDirectory&) = delete;
  ~TempDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

inline void write_file(const std::filesystem::path& path, const std::vector<char>& bytes = {}) {
  std::ofstream file;
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.open(path, std::ios::binary | std::ios::trunc);
  if (!bytes.empty()) file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  file.close();
}
} // namespace test
