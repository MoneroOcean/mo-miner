// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <string_view>

namespace mom::amd {

constexpr std::string_view base_architecture(std::string_view architecture) {
  return architecture.substr(0, architecture.find(':'));
}

// These int8 WMMA kernels require RDNA4's wave32 operand layout, not just any matrix hardware.
// HIP may append feature flags; never infer support for an unknown or future gfx target.
constexpr bool has_gfx12_int8_wmma(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1200" || architecture == "gfx1201";
}

// RDNA3 and RDNA3.5 int8 WMMA (v_wmma_i32_16x16x16_iu8 with the gfx11 operand layout).
constexpr bool has_gfx11_int8_wmma(std::string_view architecture) {
  architecture = base_architecture(architecture);
  for (const std::string_view name :
       {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"})
    if (architecture == name) return true;
  return false;
}

// gfx11 targets whose SIMDs hold 1,536 VGPR entries per lane (Navi 31/32 and Strix Halo) rather than 1,024: kernels
// sized for that file (a few hundred VGPRs at several waves per SIMD) would spill elsewhere.
constexpr bool has_gfx11_large_vgpr_file(std::string_view architecture) {
  architecture = base_architecture(architecture);
  return architecture == "gfx1100" || architecture == "gfx1101" || architecture == "gfx1151";
}

// Packed int8 dot products without matrix cores, per target as LLVM's AMDGPU feature tables define them: dot1-insts
// v_dot4_i32_i8 on Vega 20, RDNA1 Navi 12/14 and RDNA2 (1), dot8-insts v_dot4_i32_iu8 on RDNA3 and RDNA4 (2), none on
// earlier GCN and Navi 10 (0). Any other target is unlisted (-1): its callers probe by compiling. An entry naming a
// feature the target lacks cannot run wrong code: HIPRTC rejects the builtin and the caller keeps its portable route.
constexpr int int8_dot4_kind(std::string_view architecture) {
  architecture = base_architecture(architecture);
  for (const std::string_view name :
       {"gfx906", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"})
    if (architecture == name) return 1;
  for (const std::string_view name :
       {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201"})
    if (architecture == name) return 2;
  for (const std::string_view name :
       {"gfx700", "gfx701", "gfx702", "gfx703", "gfx704", "gfx705", "gfx801", "gfx802", "gfx803", "gfx805", "gfx810",
        "gfx900", "gfx902", "gfx904", "gfx909", "gfx90c", "gfx1010"})
    if (architecture == name) return 0;
  return -1;
}

} // namespace mom::amd
