// A device function refuses a job it cannot mine by throwing a JOB_REFUSED string; Core tells that apart from a
// device failure, which replaces the worker process.
#include "test-common.h"

#include "../../native/exception-policy.h"

template <typename Throw> static bool refused(Throw throw_it) {
  try {
    throw_it();
  } catch (...) { return current_exception_refuses_job(); }
  return false;
}

int main() {
  assert(refused([] { throw std::string(JOB_REFUSED) + "unknown etchash seed hash"; }));
  assert(!refused([] { throw std::string("Can't allocate etchash SYCL input buffers"); }));
  assert(!refused([] { throw std::runtime_error(std::string(JOB_REFUSED) + "not a command string"); }));
  assert(!refused([] { throw 1; }));
}
