"use strict";

const path = require("node:path");

// npm prepends each ancestor bin directory and its own node-gyp shim before the caller PATH.
function npmEnvironment(original, platform = "linux", project, cli, event = "build:release") {
  const windows = platform === "win32";
  const api = windows ? path.win32 : path.posix;
  const root = project || (windows ? "C:\\source\\project" : "/source/project");
  const npmCli = cli || (windows ? "C:\\tools\\npm\\bin\\npm-cli.js" : "/tools/npm/bin/npm-cli.js");
  const prefix = [];
  for (let directory = root; ; directory = api.dirname(directory)) {
    prefix.push(api.join(directory, "node_modules/.bin"));
    if (api.dirname(directory) === directory) { break; }
  }
  prefix.push(api.resolve(api.dirname(npmCli), "../node_modules/@npmcli/run-script/lib/node-gyp-bin"));
  return { [windows ? "Path" : "PATH"]: [ ...prefix, original ].join(api.delimiter),
    npm_package_json: api.join(root, "package.json"), npm_execpath: npmCli,
    npm_lifecycle_event: event, ...(event === "build:release" ? { npm_config_jobs: "4" } : {}) };
}

module.exports = { npmEnvironment };
