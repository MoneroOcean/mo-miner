// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#pragma once

#include <limits>
#include <string>
#include <utility>
#include <vector>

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
    if (Handle program = std::exchange(program_, nullptr)) (void)api_.destroy_program(&program);
  }
  ~RtcProgram() { reset(); }
};

// Retrieve a runtime-compiled program's build log while its handle is still live, stripping any
// embedded NUL terminator returned by NVRTC/HIPRTC log-size queries.
template <typename Api, typename Handle> std::string rtc_program_log(Api& api, Handle program) {
  size_t size = 0;
  std::string log;
  if (program != nullptr && api.get_log_size(program, &size) == 0 && size) {
    log.resize(size);
    if (api.get_log(program, log.data()) == 0)
      log.resize(log.find('\0') == std::string::npos ? log.size() : log.find('\0'));
    else log.clear();
  }
  return log;
}

// Query the build log while its program is alive. NVRTC and HIPRTC both return zero on success, and
// the size they report counts the log's terminating NUL, which must not reach the error message.
template <typename Api, typename Status, typename Handle>
std::string rtc_error(Api& api, Status status, Handle program, const std::string& operation) {
  const std::string log = rtc_program_log(api, program);
  return operation + ": " + api.error_string(status) + (log.empty() ? "" : "\n" + log);
}

// Compile runtime-compiler source into a bounded output binary and destroy the program before returning.
// Calls `on_error(operation, status, program)` on failure or out-of-range size; returns empty if it returns.
template <typename Api, typename Handle, typename Status, typename GetSizeFn, typename GetCodeFn, typename OnError>
std::vector<char>
compile_rtc_binary(Api& api, Status success, const char* const source, const char* const filename, int header_count,
                   const char* const* const headers, const char* const* const header_names, int option_count,
                   const char* const* const options, GetSizeFn&& get_size, GetCodeFn&& get_code, size_t max_bytes,
                   const char* const create_op, const char* const compile_op, const char* const size_op,
                   const char* const code_op, const char* const range_op, OnError&& on_error) {
  RtcProgram<Api, Handle> program(api);
  Status status = api.create_program(program.address(), source, filename, header_count, headers, header_names);
  if (status != success) {
    on_error(create_op, status, program.get());
    return {};
  }
  status = api.compile_program(program.get(), option_count, options);
  if (status != success) {
    on_error(compile_op, status, program.get());
    return {};
  }
  size_t bytes = 0;
  status = get_size(program.get(), &bytes);
  if (status != success) {
    on_error(size_op, status, program.get());
    return {};
  }
  if (!bytes || bytes > max_bytes) {
    on_error(range_op, success, nullptr);
    return {};
  }
  std::vector<char> image(bytes);
  status = get_code(program.get(), image.data());
  if (status != success) {
    on_error(code_op, status, program.get());
    return {};
  }
  return image;
}

} // namespace mom
