"use strict";

const { describe } = require("./logic/support");

describe("JavaScript logic tests", () => {
  describe("Core configuration and runtime", () => { require("./logic/core"); });
  describe("Mining orchestration", () => { require("./logic/mining"); });
  describe("Pool transport and protocols", () => { require("./logic/pool"); });
  describe("Native proxy submission", () => { require("./logic/proxy-submit"); });
  describe("Native proxy pool negotiation", () => { require("./logic/proxy-pool"); });
  describe("Proof-of-work protocol adapters", () => { require("./logic/pow-protocols"); });
  describe("ZHash-family protocols", () => { require("./logic/zelhash"); });
  describe("FishHash and Kaspa-family protocols", () => { require("./logic/fishhash"); });
  describe("BeamHash III protocol", () => { require("./logic/beamhash"); });
  describe("Cortex protocol", () => { require("./logic/cortex"); });
  describe("ProgPoW 0.9.2 protocols", () => { require("./logic/progpow-pools"); });
  describe("Verthash protocol", () => { require("./logic/verthash"); });
  describe("XELIS v3 protocol", () => { require("./logic/xelishashv3"); });
  describe("NexaPoW protocol", () => { require("./logic/nexapow"); });
  describe("QPoW protocol", () => { require("./logic/qpow"); });
  describe("IPC follow-on lifecycle", () => { require("./ipc-followon"); });
});
