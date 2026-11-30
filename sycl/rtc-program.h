// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#pragma once

#include <string>
#include <utility>

namespace mom {

// Both runtime compilers can return a handle on failed creation. Own the output slot before
// calling create_program, and clear it before destruction so cleanup can never release it twice.
template <typename Api, typename Handle> class RtcProgram {
  Api& api_;
  Handle program_ = nullptr;

public:
  explicit RtcProgram(Api& api) noexcept : api_(api) {}
  RtcProgram(const RtcProgram&) = delete;
  RtcProgram& operator=(const RtcProgram&) = delete;

  Handle* address() noexcept { return &program_; }
  Handle get() const noexcept { return program_; }

  void reset() noexcept {
    if (Handle program = std::exchange(program_, nullptr))
      (void)api_.destroy_program(&program);
  }
  ~RtcProgram() { reset(); }
};

// Query the build log while its program is alive. NVRTC and HIPRTC both return zero on success.
template <typename Api, typename Status, typename Handle>
std::string rtc_error(Api& api, Status status, Handle program, const std::string& operation) {
  size_t size = 0;
  std::string log;
  if (program != nullptr && api.get_log_size(program, &size) == 0 && size) {
    log.resize(size);
    (void)api.get_log(program, log.data());
  }
  return operation + ": " + api.error_string(status) + (log.empty() ? "" : "\n" + log);
}

} // namespace mom
