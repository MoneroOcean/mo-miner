// Common worker side of the extracted Core compute catch for graph and DAG submissions.
#pragma once

#include "exception-policy.h"
#include "test-check.h"

static int calls, errors, clears;
static bool m_has_fn = true, last_device_failed;
static std::string last_error;

// These device functions never refuse a job (JOB_REFUSED, native/core.h), so a refusal is a test failure.
template <typename Token> static void send_job_refusal(const std::string&, const Token&) { std::abort(); }
static void send_error(const std::string& message, bool device_failed) {
  ++errors;
  last_error = message;
  last_device_failed = device_failed;
}

static void clear_fn() {
  ++clears;
  m_has_fn = false;
}

// Exactly one report and one clear per failed dispatch. No work may be dispatched after that.
static bool worker_outcome(bool failed) { return errors == failed && clears == failed && m_has_fn != failed; }

// Bind each real entry to the fixture's state. A nested worker retry restores the outer binding on unwind.
template <typename State> static State* active_state;
template <typename State> static State& persistentDeviceState(const std::string& dev) {
  test::require(dev == "fixture" && active_state<State>, "entry device binding changed");
  return *active_state<State>;
}

template <typename State> struct SubmittedState {
  State state;
  State* previous = std::exchange(active_state<State>, &state);
  ~SubmittedState() { active_state<State> = previous; }
};
