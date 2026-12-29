// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include "consts.h"

#include <exception>
#include <string>

// "<context>: <detail>" for the exception being handled (call only from a catch block). Commands
// throw std::string; SYCL, allocation and system failures derive from std::exception.
inline std::string describe_current_exception(const char* const context) {
  try {
    throw;
  } catch (const std::string& error) {
    return std::string(context) + ": " + error;
  } catch (const std::exception& error) { return std::string(context) + ": " + error.what(); } catch (...) {
    return context;
  }
}

// Whether the exception being handled refuses the job (JOB_REFUSED; call only from a catch block): a check of the job's
// own fields failed (refuse_job_on_error) or a device function cannot mine it.
inline bool current_exception_refuses_job() {
  try {
    throw;
  } catch (const std::string& error) { return error.rfind(JOB_REFUSED, 0) == 0; } catch (...) {
    return false;
  }
}

// Run a check of the job's own fields. Its failure (a std::string) becomes the job's refusal, which fails the pool that
// sent it. Only such checks are wrapped: a local fault while the job is set up (memory, runtime or device) keeps its
// own message and is reported as an error, or as a device failure of a GPU job, which replaces the worker.
template <class Check> decltype(auto) refuse_job_on_error(Check&& check) {
  try {
    return check();
  } catch (const std::string& error) {
    if (error.rfind(JOB_REFUSED, 0) == 0) throw;
    throw std::string(JOB_REFUSED) + error;
  }
}
