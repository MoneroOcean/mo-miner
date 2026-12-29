#include "../../sycl/jit-cache.h"

#include "test-files.h"
#include "test-threads.h"

namespace {

void test_hash() {
  assert(mom::jit_cache::hash("") == 1469598103934665603ULL);
  assert(mom::jit_cache::hash("abc") == 0xe16801510db89efdULL);
  assert(mom::jit_cache::hash("abc") == mom::jit_cache::hash(std::string("abc")));
}

unsigned temporary_entries(const std::filesystem::path& parent, const std::filesystem::path& target) {
  const std::string prefix = target.filename().string() + ".tmp-";
  unsigned entries = 0;
  for (const auto& entry : std::filesystem::directory_iterator(parent)) {
    if (entry.path().filename().string().compare(0, prefix.size(), prefix) == 0) ++entries;
  }
  return entries;
}

void test_read_write(const std::filesystem::path& root) {
  const std::vector<char> bytes{'j', 'i', 't', '\0', 'c', 'a', 'c', 'h', 'e'};
  const std::filesystem::path explicit_path = root / "nested" / "cache.bin";
  mom::jit_cache::write(explicit_path, bytes);
  assert(std::filesystem::exists(explicit_path));
  assert(mom::jit_cache::read(explicit_path) == bytes);

  assert(mom::jit_cache::read(root / "missing.bin").empty());
  // A rejected image must fall through to recompilation. A missing image never reaches the driver.
  assert(mom::jit_cache::load(explicit_path,
                              [&](const char* image) { return std::equal(bytes.begin(), bytes.end(), image); }));
  // A different worker can publish a new image while this driver is checking the old one.
  const std::vector<char> replacement{'n', 'e', 'w'};
  assert(!mom::jit_cache::load(explicit_path, [&](const char*) {
    mom::jit_cache::write(explicit_path, replacement);
    return false;
  }));
  assert(mom::jit_cache::read(explicit_path) == replacement);
  assert(!mom::jit_cache::load(root / "missing.bin", [](const char*) {
    assert(false);
    return true;
  }));
  const std::filesystem::path empty_path = root / "empty.bin";
  test::write_file(empty_path);
  assert(mom::jit_cache::read(empty_path).empty());
  mom::jit_cache::write(empty_path, bytes);
  assert(mom::jit_cache::read(empty_path) == bytes);

  const std::vector<char> limited_bytes{'1', '2', '3', '4', '5'};
  const std::filesystem::path limited_path = root / "limited.bin";
  mom::jit_cache::write(limited_path, limited_bytes);
  assert(mom::jit_cache::read(limited_path, 0).empty());
  assert(mom::jit_cache::read(limited_path, 4).empty());
  assert(mom::jit_cache::read(limited_path, limited_bytes.size()) == limited_bytes);

  const std::filesystem::path replacement_path = root / "replacement.bin";
  const std::vector<char> old_bytes{'o', 'l', 'd'};
  test::write_file(replacement_path, old_bytes);
  assert(mom::jit_cache::read(replacement_path) == old_bytes);
  mom::jit_cache::write(replacement_path, bytes);
  assert(mom::jit_cache::read(replacement_path) == bytes);

  const std::filesystem::path empty_write_path = root / "empty-write.bin";
  mom::jit_cache::write(empty_write_path, {});
  assert(!std::filesystem::exists(empty_write_path));
}

void test_failed_writes_preserve_targets(const std::filesystem::path& root) {
  const std::vector<char> bytes{'x'};

  const std::vector<char> sentinel_bytes{'s', 'e', 'n', 't', 'i', 'n', 'e', 'l'};
  for (bool empty : {true, false}) {
    const auto directory = root / (empty ? "empty-directory" : "nonempty-directory");
    assert(std::filesystem::create_directory(directory));
    const auto sentinel = directory / "sentinel";
    if (!empty) test::write_file(sentinel, sentinel_bytes);
    mom::jit_cache::write(directory, bytes);
    assert(std::filesystem::is_directory(directory));
    if (empty) assert(std::filesystem::is_empty(directory));
    else assert(mom::jit_cache::read(sentinel) == sentinel_bytes);
    assert(temporary_entries(root, directory) == 0);
  }

  const std::filesystem::path parent_file = root / "parent-file";
  const std::vector<char> parent_bytes{'p', 'a', 'r', 'e', 'n', 't'};
  test::write_file(parent_file, parent_bytes);
  const std::filesystem::path invalid_target = parent_file / "cache.bin";
  mom::jit_cache::write(invalid_target, bytes);
  assert(std::filesystem::is_regular_file(parent_file));
  assert(mom::jit_cache::read(parent_file) == parent_bytes);
  assert(!std::filesystem::exists(invalid_target));
  assert(temporary_entries(root, parent_file) == 0);
}

void test_concurrent_writes(const std::filesystem::path& root) {
  const std::filesystem::path directory = root / "concurrent";
  const std::filesystem::path path = directory / "cache.bin";
  const std::vector<char> bytes(4096, static_cast<char>(0xa5));
  constexpr unsigned writers = 16;
  test::Barrier start(writers);
  test::run_threads(writers, [&](unsigned) {
    start.arrive_and_wait();
    mom::jit_cache::write(path, bytes);
  });

  assert(mom::jit_cache::read(path) == bytes);
  unsigned entries = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    ++entries;
    assert(entry.path() == path);
  }
  assert(entries == 1);
}

} // namespace

int main() {
  const test::TempDirectory temporary("mom-jit-cache-test-");
  test_hash();
  test_read_write(temporary.path);
  test_failed_writes_preserve_targets(temporary.path);
  test_concurrent_writes(temporary.path);
}
