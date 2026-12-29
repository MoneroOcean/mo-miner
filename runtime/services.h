#pragma once
#include <uv.h>
#include <string>

namespace facebook::jsi { class Runtime; }
namespace mom::runtime {
// OS/crypto/compression primitives used by the maintained controller. No external tools/DSOs.
void installServices(facebook::jsi::Runtime& runtime);

// libuv reports the required size including the terminator on overflow and excluding it on success.
inline int readEnvironment(const char* name, std::string& value) {
  value.resize(256);
  size_t size = value.size();
  int status = uv_os_getenv(name, value.data(), &size);
  if (status == UV_ENOBUFS) {
    value.resize(size);
    status = uv_os_getenv(name, value.data(), &size);
  }
  if (!status) { value.resize(size); }
  return status;
}

// Synchronous libuv requests still allocate result storage, which must be cleaned on every exit.
struct FsRequest {
  uv_fs_t request{};
  ~FsRequest() { uv_fs_req_cleanup(&request); }
};

// Own the descriptor through native/JS/allocation failures. Explicit close reports errors once;
// cleanup never closes a recycled descriptor after a failed close or throws while unwinding.
struct FileDescriptor {
  int fd;
  FileDescriptor(const char* path, int flags, int mode = 0) {
    FsRequest open;
    fd = uv_fs_open(nullptr, &open.request, path, flags, mode, nullptr);
  }
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;
  int close() noexcept {
    const int value = fd;
    fd = -1;
    if (value < 0) { return 0; }
    FsRequest request;
    return uv_fs_close(nullptr, &request.request, value, nullptr);
  }
  ~FileDescriptor() { (void)close(); }

  // The caller checks the open result and enforces its own limit before appending each chunk.
  template <unsigned blockSize, typename Append> int readChunks(Append append) {
    char block[blockSize];
    for (;;) {
      uv_buf_t buffer = uv_buf_init(block, blockSize);
      FsRequest read;
      const auto size = uv_fs_read(nullptr, &read.request, fd, &buffer, 1, -1, nullptr);
      if (size <= 0) { return static_cast<int>(size); }
      append(block, static_cast<size_t>(size));
    }
  }
};
} // namespace mom::runtime
