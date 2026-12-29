// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include "async-worker.h"
#include <node_api.h>
#include <array>
#include <iterator>

// Development-only adapter. The mining worker owns no Node/V8/N-API state; this channel
// translates its existing events and keeps TSFN/reference lifetimes on the original Node path.
class NodeWorkerEvents final : public WorkerEvents {
  class NapiFailure {};
  using EventType = WorkerEvent::Type;
  // The JS constructor and WorkerEvent use the same progress / complete / error order.
  static_assert(int(EventType::progress) == 0 && int(EventType::complete) == 1 && int(EventType::error) == 2);
  using CallbackState = std::array<napi_ref, 3>;
  napi_env m_env;
  std::unique_ptr<CallbackState> m_callbacks;
  napi_threadsafe_function m_tsfn{};

public:
  static void check(napi_env env, const napi_status status) {
    if (status == napi_ok) { return; }
    if (env && status != napi_pending_exception) {
      const napi_extended_error_info* info = nullptr;
      napi_get_last_error_info(env, &info);
      napi_throw_error(env, nullptr, info && info->error_message ? info->error_message : "Node-API call failed");
    }
    throw NapiFailure{};
  }

  static void report_current_exception(napi_env env) noexcept {
    if (!env) { return; }
    try {
      throw;
    } catch (const NapiFailure&) {
    } catch (...) {
      handle_worker_exception("Native addon exception",
                              [env](const char* const message) { napi_throw_error(env, nullptr, message); });
    }
  }

private:
  static napi_value make_string(napi_env env, const std::string& value) {
    napi_value result = nullptr;
    check(env, napi_create_string_utf8(env, value.c_str(), value.size(), &result));
    return result;
  }

  static napi_value callback_value(napi_env env, napi_ref ref) {
    napi_value callback = nullptr;
    check(env, napi_get_reference_value(env, ref, &callback));
    return callback;
  }

  // Thread-safe-function callback on the JS thread: take ownership of one queued worker event and
  // invoke the matching JS callback (progress, error or complete). Teardown calls carry no env.
  static void call_event(napi_env env, napi_value, void* context, void* data) {
    std::unique_ptr<WorkerEvent> event(static_cast<WorkerEvent*>(data));
    if (!env || !context || !event) { return; }
    try {
      const CallbackState& callbacks = *static_cast<CallbackState*>(context);
      const napi_value callback = callback_value(env, callbacks.at(static_cast<size_t>(event->type)));
      napi_value global = nullptr;
      check(env, napi_get_global(env, &global));

      napi_value argv[2]{};
      size_t argc = 0;
      if (event->type == EventType::error) {
        check(env, napi_create_error(env, nullptr, make_string(env, event->error), &argv[0]));
        argc = 1;
      } else if (event->type == EventType::progress) {
        check(env, napi_create_object(env, &argv[1]));
        for (const auto& [key, value] : event->values)
          check(env, napi_set_named_property(env, argv[1], key.c_str(), make_string(env, value)));
        argv[0] = make_string(env, event->name);
        argc = 2;
      }
      check(env, napi_call_function(env, global, callback, argc, argv, nullptr));
    } catch (...) {
      report_current_exception(env);
      // Node's legacy N-API callback policy can warn and swallow a pending exception, leaving
      // the worker alive forever. Route it through the normal uncaughtException boundary in
      // every supported Node version; an installed handler may still close/recover the worker.
      napi_value exception = nullptr;
      if (napi_get_and_clear_last_exception(env, &exception) == napi_ok && exception) {
        napi_fatal_exception(env, exception);
      }
    }
  }

  static void finalize_callbacks(napi_env env, void* data, void*) noexcept {
    std::unique_ptr<CallbackState> callbacks(static_cast<CallbackState*>(data));
    if (!env || !callbacks) return;
    for (const auto ref : *callbacks) {
      if (ref) napi_delete_reference(env, ref);
    }
  }

public:
  NodeWorkerEvents(napi_env env, const std::array<napi_value, 3>& callbacks)
      : m_env(env), m_callbacks(std::make_unique<CallbackState>()) {
    try {
      for (size_t i = 0; i < callbacks.size(); ++i) {
        napi_ref ref{};
        check(env, napi_create_reference(env, callbacks[i], 1, &ref));
        (*m_callbacks)[i] = ref;
      }
    } catch (...) {
      finalize_callbacks(env, m_callbacks.release(), nullptr);
      throw;
    }
  }

  ~NodeWorkerEvents() override {
    finish();
    if (m_callbacks) { finalize_callbacks(m_env, m_callbacks.release(), nullptr); }
  }

  void start() override {
    const auto resource_name = make_string(m_env, "core::events");
    check(m_env, napi_create_threadsafe_function(m_env, callback_value(m_env, m_callbacks->front()), nullptr,
                                                 resource_name, 0, 1, m_callbacks.get(), finalize_callbacks,
                                                 m_callbacks.get(), call_event, &m_tsfn));
    m_callbacks.release();
  }

  void finish() noexcept override {
    if (m_tsfn) {
      napi_release_threadsafe_function(m_tsfn, napi_tsfn_release);
      m_tsfn = nullptr;
    }
  }

  void publish(WorkerEvent event) noexcept override {
    if (!m_tsfn) return;
    try {
      auto queued = std::make_unique<WorkerEvent>(std::move(event));
      if (napi_call_threadsafe_function(m_tsfn, queued.get(), napi_tsfn_blocking) == napi_ok) queued.release();
    } catch (...) {
      // Event delivery is best-effort if allocating its payload fails.
    }
  }
};

class AsyncWorkerWrapper {
  napi_env env;
  std::array<napi_value, 3> args{};
  size_t argc = args.size();
  napi_value self{};

  void check(napi_status status) const { NodeWorkerEvents::check(env, status); }

  napi_valuetype type_of(napi_value value) const {
    napi_valuetype type;
    check(napi_typeof(env, value, &type));
    return type;
  }

  napi_value type_error(const char* message) const {
    napi_throw_type_error(env, nullptr, message);
    return nullptr;
  }

  std::string to_string(napi_value value) const {
    napi_value str = value;
    if (type_of(value) != napi_string) check(napi_coerce_to_string(env, value, &str));
    size_t length = 0;
    check(napi_get_value_string_utf8(env, str, nullptr, 0, &length));
    std::string buffer(length + 1, '\0');
    check(napi_get_value_string_utf8(env, str, buffer.data(), buffer.size(), &length));
    buffer.resize(length);
    return buffer;
  }

  // One stack frame per JS call, including reentrant calls from property getters.
  explicit AsyncWorkerWrapper(napi_env env) : env(env) {}
  template <auto Method> static napi_value invoke(napi_env env, napi_callback_info info) {
    try {
      AsyncWorkerWrapper call(env);
      call.check(napi_get_cb_info(env, info, &call.argc, call.args.data(), &call.self, nullptr));
      return (call.*Method)();
    } catch (...) {
      NodeWorkerEvents::report_current_exception(env);
      return nullptr;
    }
  }

  static void finalize(napi_env, void* data, void*) { delete static_cast<AsyncWorker*>(data); }

  napi_value New() const {
    if (argc < args.size()) return type_error("AsyncWorker requires progress, complete, and error callbacks");
    for (auto callback : args)
      if (type_of(callback) != napi_function) return type_error("AsyncWorker callbacks must be functions");

    auto worker = create_worker(std::make_unique<NodeWorkerEvents>(env, args));
    check(napi_wrap(env, self, worker.get(), finalize, nullptr, nullptr));
    worker.release();
    return self;
  }

  // JS sendToCpp(name, values?): validate and convert the message, then post it to the worker.
  napi_value sendToCpp() const {
    debug_async_worker("sendToCpp entered");
    if (!argc) return type_error("sendToCpp requires a message name");
    if (type_of(args[0]) != napi_string) return type_error("sendToCpp message name must be a string");
    AsyncWorker* worker = nullptr;
    check(napi_unwrap(env, self, reinterpret_cast<void**>(&worker)));
    std::string message_name = to_string(args[0]);
    MessageValues values;
    const auto type = argc > 1 ? type_of(args[1]) : napi_undefined;
    if (type != napi_undefined && type != napi_null) {
      if (type != napi_object) return type_error("sendToCpp values must be an object");
      napi_value names;
      uint32_t length;
      check(napi_get_property_names(env, args[1], &names));
      check(napi_get_array_length(env, names, &length));
      for (uint32_t i = 0; i < length; ++i) {
        napi_value key, value;
        check(napi_get_element(env, names, i, &key));
        check(napi_get_property(env, args[1], key, &value));
        values[to_string(key)] = to_string(value);
      }
    }
    // post() can block on the first message (it starts the compute thread) and on the queue lock.
    debug_async_worker("sendToCpp queueing ", message_name);
    worker->post(Message(std::move(message_name), std::move(values)));
    debug_async_worker("sendToCpp done");
    return nullptr;
  }

  napi_value exitNow() const {
    int32_t code = 0;
    if (argc) {
      if (type_of(args[0]) != napi_number) return type_error("exitNow code must be a number");
      check(napi_get_value_int32(env, args[0], &code));
    }
    // Flush all streams then terminate without running destructors/atexit; the
    // worker thread may still be busy and a clean shutdown could deadlock.
    std::fflush(nullptr);
    std::_Exit(code);
  }

public:
  static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor properties[] = {{"sendToCpp", nullptr, invoke<&AsyncWorkerWrapper::sendToCpp>, nullptr,
                                              nullptr, nullptr, napi_default, nullptr}};
    napi_value cons = nullptr;
    NodeWorkerEvents::check(env,
                            napi_define_class(env, "AsyncWorker", NAPI_AUTO_LENGTH, invoke<&AsyncWorkerWrapper::New>,
                                              nullptr, std::size(properties), properties, &cons));
    NodeWorkerEvents::check(env, napi_set_named_property(env, exports, "AsyncWorker", cons));
    napi_property_descriptor module_properties[] = {
        {"exitNow", nullptr, invoke<&AsyncWorkerWrapper::exitNow>, nullptr, nullptr, nullptr, napi_default, nullptr}};
    NodeWorkerEvents::check(env, napi_define_properties(env, exports, std::size(module_properties), module_properties));
    return exports;
  }
};
