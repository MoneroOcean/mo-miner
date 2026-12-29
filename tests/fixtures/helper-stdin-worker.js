"use strict";

process.env["MOM_CLUSTER_WORKER"] = "1";
process.env["thread_id"] = process.env["MOM_TEST_THREAD_ID"] ?? "0";
process.env["log_level"] = "0";

const { EventEmitter } = require("node:events");
const helper = require("../../helper");
const from = new EventEmitter();

helper.create_core = () => ({
  from,
  emit_to(type, data) {
    if (type === "bench") { process.stdout.write("HELPER_STDIN_BENCH " + JSON.stringify(data) + "\n"); }
    if (type === "bench" && process.env["MOM_TEST_CORE_ERRORS"] === "1") {
      from.emit("error", { message: "lost device", device_failed: "1" });
      from.emit("error", { message: "plain error", device_failed: "yes" });
      from.emit("error", { message: "Bad input length", job_rejected: "1", job_token: "7" });
      from.emit("error", { message: "no token", job_rejected: "1" });
    }
    if (type === "close") { setImmediate(() => from.emit("close")); }
  },
});
helper.exit_now = (code) => process.exit(code);
helper.cluster_process();
