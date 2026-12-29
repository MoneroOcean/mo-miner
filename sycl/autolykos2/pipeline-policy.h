// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>

// Learn from six completed, distinct batches: two warmups, then split/mono/mono/split.
// The caller holds the state mutex and observes only a successful dispatch's normal result.
struct AutolykosPipelineSelection {
  uint32_t n = 0, intensity = 0;
  unsigned workgroup = 0, phase = 0;
  double split_us = 0, mono_us = 0;
  bool monolithic = false;

  static bool eligible(const bool cuda, const bool table, const bool test, const bool split_override,
                       const bool profile_override) {
    return cuda && table && !test && !split_override && !profile_override;
  }

  // Relearn only when the workload shape changes; an override never alters the cached choice.
  bool select(const uint32_t next_n, const uint32_t next_intensity, const unsigned next_workgroup, const bool allowed,
              const bool fallback) {
    if (!allowed) return fallback;
    if (n != next_n || intensity != next_intensity || workgroup != next_workgroup) {
      *this = {};
      n = next_n;
      intensity = next_intensity;
      workgroup = next_workgroup;
    }
    return phase < 6 ? phase == 0 || phase == 2 || phase == 5 : !monolithic;
  }

  // Count only completed batches and keep split across noise; 5% is a throughput margin.
  void observe(const double elapsed_us) {
    if (phase >= 6 || !std::isfinite(elapsed_us) || elapsed_us <= 0) return;
    if (phase >= 2) {
      // A first-use JIT compilation can fall inside either timed pair. Use its faster completed dispatch.
      double& best = phase == 2 || phase == 5 ? split_us : mono_us;
      if (best == 0 || elapsed_us < best) best = elapsed_us;
    }
    if (++phase == 6) {
      monolithic = mono_us <= split_us / 1.05;
      std::fprintf(stderr, "Autolykos2: selected %s pipeline (split %.2f, monolithic %.2f MH/s)\n",
                   monolithic ? "monolithic" : "split", intensity / split_us, intensity / mono_us);
    }
  }
};
