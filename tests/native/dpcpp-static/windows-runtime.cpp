// Build only. Keep a host API reference live through /opt:ref so the link
// reaches the static Unified Runtime registry and its adapter factories.
#include <sycl/sycl.hpp>

int main() {
  return sycl::platform::get_platforms().empty() ? 0 : 1;
}
