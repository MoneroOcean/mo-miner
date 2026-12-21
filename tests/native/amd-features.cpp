// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "../../sycl/amd-features.h"

#include <cassert>
#include <initializer_list>
#include <string_view>
#include <utility>

int main() {
  using mom::amd::has_gfx12_int8_wmma;
  for (const std::string_view architecture : {"gfx1200", "gfx1201", "gfx1200:xnack-", "gfx1201:sramecc-:xnack+"})
    assert(has_gfx12_int8_wmma(architecture));
  for (const std::string_view architecture :
       {"",         "unknown",     "gfx803",  "gfx900",         "gfx906",   "gfx908",   "gfx90a",  "gfx942", "gfx1010",
        "gfx1030",  "gfx1100",     "gfx1101", "gfx1102",        "gfx1150",  "gfx1151",  "gfx12",   "gfx120", "gfx1202",
        "gfx12000", "gfx1200junk", "gfx1300", "gfx1100:xnack-", ":gfx1200", " gfx1200", "gfx1200 "})
    assert(!has_gfx12_int8_wmma(architecture));
  static_assert(has_gfx12_int8_wmma("gfx1200"));
  static_assert(!has_gfx12_int8_wmma("gfx1100"));

  using mom::amd::int8_dot4_kind;
  for (const std::string_view architecture : {"gfx906", "gfx906:sramecc-:xnack-", "gfx1011", "gfx1012", "gfx1030",
                                              "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"})
    assert(int8_dot4_kind(architecture) == 1);
  for (const std::string_view architecture : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
                                              "gfx1152", "gfx1153", "gfx1200", "gfx1201:xnack-"})
    assert(int8_dot4_kind(architecture) == 2);
  // Earlier GCN and Navi 10 have no dot instructions; CDNA, future and malformed names are unlisted (-1) and probed.
  for (const std::string_view architecture : {"gfx803", "gfx900", "gfx902", "gfx904", "gfx909", "gfx90c", "gfx1010"})
    assert(int8_dot4_kind(architecture) == 0);
  for (const std::string_view architecture : {"", "unknown", "gfx908", "gfx90a", "gfx942", "gfx103", "gfx1300",
                                              ":gfx1030", " gfx1030", "gfx1030 ", "gfx11000"})
    assert(int8_dot4_kind(architecture) == -1);
  using mom::amd::has_dot8_u4;
  for (const unsigned architecture : {0x906u, 0x908u, 0x90au, 0x940u, 0x942u, 0x950u, 0x1011u, 0x1012u, 0x1030u, 0x1031u,
                                      0x1036u, 0x1100u, 0x1103u, 0x1150u, 0x1153u, 0x1200u, 0x1201u})
    assert(has_dot8_u4(architecture));
  for (const unsigned architecture : {0u, 0x803u, 0x900u, 0x902u, 0x904u, 0x909u, 0x90cu, 0x1010u, 0x1013u, 0x1037u,
                                      0x103u, 0x1104u, 0x1202u, 0x1300u})
    assert(!has_dot8_u4(architecture));
  static_assert(has_dot8_u4(0x1030u) && !has_dot8_u4(0x1010u));
  using mom::amd::prefers_c30_wide_edges;
  // W6800 (256 bit, 1000 MHz as ROCm reports GDDR6) takes 8-byte records, the RX 9060 XT (128 bit, 1258 MHz) 6-byte.
  static_assert(prefers_c30_wide_edges(256, 1000000) && !prefers_c30_wide_edges(128, 1258000));
  assert(mom::amd::gddr6_peak_gbps(256, 1000000) == 512.0);
  assert(prefers_c30_wide_edges(256, 1218750));  // RX 7800 XT, 624 GB/s: predicted, unvalidated
  for (const auto& [bus, clock] : {std::pair{0, 1000000}, std::pair{256, 0}, std::pair{-1, -1}, std::pair{192, 1000000}})
    assert(!prefers_c30_wide_edges(bus, clock));
  using mom::amd::has_gfx11_int8_wmma;
  for (const std::string_view architecture :
       {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1100:xnack-"})
    assert(has_gfx11_int8_wmma(architecture));
  for (const std::string_view architecture : {"", "gfx1030", "gfx1200", "gfx1201", "gfx110", "gfx11000", " gfx1100"})
    assert(!has_gfx11_int8_wmma(architecture));
  using mom::amd::has_gfx11_large_vgpr_file;
  for (const std::string_view architecture : {"gfx1100", "gfx1101", "gfx1151", "gfx1100:xnack-", "gfx1101:sramecc+"})
    assert(has_gfx11_large_vgpr_file(architecture));
  for (const std::string_view architecture : {"", "gfx1102", "gfx1103", "gfx1150", "gfx1152", "gfx1153", "gfx1030",
                                              "gfx1200", "gfx1201", "gfx110", "gfx11000", " gfx1100"})
    assert(!has_gfx11_large_vgpr_file(architecture));
  using mom::amd::prefers_pearlhash_native_shape;
  for (const std::string_view architecture : {"gfx1200", "gfx1201", "gfx1101", "gfx1101:sramecc+", "gfx1201:xnack-"})
    assert(prefers_pearlhash_native_shape(architecture));
  // Navi 31 measured a loss; the other gfx11 targets stay on the ordinary shape until measured.
  for (const std::string_view architecture : {"", "gfx1030", "gfx1100", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
                                              "gfx110", "gfx11010", " gfx1101", "gfx1100:xnack-"})
    assert(!prefers_pearlhash_native_shape(architecture));
  using mom::amd::pearlhash_packed_k16;
  static_assert(pearlhash_packed_k16("gfx1100", 42, 2048, 128));
  static_assert(pearlhash_packed_k16("gfx1100:xnack-", 84, 2048, 128));
  for (const int units : {0, 36, 40, 48, 72, 80, 96}) assert(!pearlhash_packed_k16("gfx1100", units, 2048, 128));
  static_assert(!pearlhash_packed_k16("gfx1101", 42, 2048, 128));
  static_assert(!pearlhash_packed_k16("gfx1100", 42, 4096, 128));
  static_assert(!pearlhash_packed_k16("gfx1100", 42, 2048, 64));
  using mom::amd::pearlhash_gfx11_prefetch;
  for (const std::string_view architecture : {"gfx1101", "gfx1101:sramecc+", "gfx1101:xnack-"})
    assert(pearlhash_gfx11_prefetch(architecture) == 3);
  for (const std::string_view architecture : {"gfx1100", "gfx1100:xnack-"})
    assert(pearlhash_gfx11_prefetch(architecture) == 1);
  // Strix Halo and Navi 33 keep the measured kernel until an A/B; the other targets never take this kernel.
  for (const std::string_view architecture : {"", "gfx1030", "gfx1102", "gfx1151", "gfx1200", "gfx1201", "gfx110",
                                              "gfx11010", " gfx1101", " gfx1100"})
    assert(pearlhash_gfx11_prefetch(architecture) == 0);
  static_assert(int8_dot4_kind("gfx1030") == 1 && int8_dot4_kind("gfx1100") == 2 && !int8_dot4_kind("gfx1010") &&
                int8_dot4_kind("gfx1300") == -1);
  using mom::amd::prefers_equihash192_7_13bit_start;
  for (const std::string_view architecture :
       {"gfx1030", "gfx1100", "gfx1101", "gfx1201", "gfx1030:xnack-", "gfx1100:xnack-", "gfx1201:sramecc+"})
    assert(prefers_equihash192_7_13bit_start(architecture));
  // The 32 MiB Infinity Cache class (the RX 9060 XT measured a loss), APUs and older or unknown targets keep 12 bits.
  for (const std::string_view architecture : {"", "gfx1031", "gfx1032", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
                                              "gfx1200", "gfx1200:xnack-", "gfx906", "gfx110", "gfx12010", " gfx1201"})
    assert(!prefers_equihash192_7_13bit_start(architecture));
  static_assert(!prefers_equihash192_7_13bit_start("gfx1200") && prefers_equihash192_7_13bit_start("gfx1201"));
  using mom::amd::prefers_zhash_13bit_later_rounds;
  for (const std::string_view architecture :
       {"gfx1030", "gfx1100", "gfx1101", "gfx1201", "gfx1030:xnack-", "gfx1100:xnack-", "gfx1201:sramecc+"})
    assert(prefers_zhash_13bit_later_rounds(architecture));
  // The 32 MiB Infinity Cache class (the RX 9060 XT measured a loss), APUs and other targets keep 12 bits.
  for (const std::string_view architecture :
       {"", "gfx1031", "gfx1032", "gfx1102", "gfx1103", "gfx1151", "gfx1200", "gfx1200:xnack-", "gfx12010", " gfx1201"})
    assert(!prefers_zhash_13bit_later_rounds(architecture));
  static_assert(!prefers_zhash_13bit_later_rounds("gfx1200") && prefers_zhash_13bit_later_rounds("gfx1201"));
  using mom::amd::prefers_zhash_parent_bin_records;
  // RDNA (gfx10, gfx11, gfx12) stores parent-bin records; GCN and malformed names keep slot records.
  for (const std::string_view architecture :
       {"gfx1010", "gfx1030", "gfx1036", "gfx1100", "gfx1151", "gfx1200", "gfx1201", "gfx1030:xnack-", "gfx1201:sramecc+"})
    assert(prefers_zhash_parent_bin_records(architecture));
  for (const std::string_view architecture :
       {"", "gfx906", "gfx90a", "gfx942", "gfx803", "gfx1301", "gfx12010", " gfx1030", "gfx103", "gfx9"})
    assert(!prefers_zhash_parent_bin_records(architecture));
  static_assert(prefers_zhash_parent_bin_records("gfx1030") && !prefers_zhash_parent_bin_records("gfx906"));
  using mom::amd::prefers_zhash_round1_quarters;
  for (const std::string_view architecture : {"gfx1030", "gfx1100", "gfx1101", "gfx1030:xnack-", "gfx1101:sramecc+"})
    assert(prefers_zhash_round1_quarters(architecture));
  // RDNA4 measured flat; other targets are unmeasured and keep eight partitions.
  for (const std::string_view architecture : {"", "gfx1031", "gfx1102", "gfx1200", "gfx1201", "gfx906", " gfx1030"})
    assert(!prefers_zhash_round1_quarters(architecture));
  using mom::amd::prefers_nexapow_deferred_y;
  for (const std::string_view architecture :
       {"gfx1030", "gfx1101", "gfx1200", "gfx1030:xnack-", "gfx1101:xnack-", "gfx1200:sramecc+"})
    assert(prefers_nexapow_deferred_y(architecture));
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1102", "gfx1201", "gfx906", " gfx1030"})
    assert(!prefers_nexapow_deferred_y(architecture));
  using mom::amd::prefers_beamhash3_paired_rounds;
  static_assert(prefers_beamhash3_paired_rounds("gfx1030") && prefers_beamhash3_paired_rounds("gfx1030:xnack-"));
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1101", "gfx1200", "gfx906", " gfx1030"})
    assert(!prefers_beamhash3_paired_rounds(architecture));
  using mom::amd::prefers_walahash_theta_fold;
  static_assert(prefers_walahash_theta_fold("gfx1030") && prefers_walahash_theta_fold("gfx1030:xnack-"));
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1101", "gfx1200", "gfx906", " gfx1030"})
    assert(!prefers_walahash_theta_fold(architecture));
  using mom::amd::prefers_walahash_amd_packed;
  static_assert(prefers_walahash_amd_packed("gfx1030") && prefers_walahash_amd_packed("gfx1030:xnack-"));
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1101", "gfx1200", "gfx906", " gfx1030"})
    assert(!prefers_walahash_amd_packed(architecture));
  using mom::amd::prefers_octopus_dot4_toom;
  static_assert(prefers_octopus_dot4_toom("gfx1030") && prefers_octopus_dot4_toom("gfx1030:xnack-"));
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1101", "gfx1200", "gfx906", " gfx1030"})
    assert(!prefers_octopus_dot4_toom(architecture));
  using mom::amd::prefers_octopus_split;
  static_assert(prefers_octopus_split("gfx1030") && prefers_octopus_split("gfx1030:xnack-"));
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1101", "gfx1200", "gfx906", " gfx1030"})
    assert(!prefers_octopus_split(architecture));
  using mom::amd::prefers_nexapow_glv;
  static_assert(prefers_nexapow_glv("gfx1030") && prefers_nexapow_glv("gfx1030:xnack-") &&
                prefers_nexapow_glv("gfx1101") && prefers_nexapow_glv("gfx1101:sramecc+"));
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1102", "gfx1200", "gfx906", " gfx1030"})
    assert(!prefers_nexapow_glv(architecture));
  using mom::amd::hoohash_run_form;
  static_assert(hoohash_run_form("gfx1030") == 2 && hoohash_run_form("gfx1030:xnack-") == 2);
  for (const std::string_view architecture : {"", "gfx1031", "gfx1100", "gfx1101", "gfx1200", "gfx1201", "gfx906"})
    assert(hoohash_run_form(architecture) == 0);
  using mom::amd::prefers_nexapow_hash_curve_overlap;
  for (const std::string_view architecture : {"gfx1201", "gfx1201:sramecc+", "gfx1201:xnack-"})
    assert(prefers_nexapow_hash_curve_overlap(architecture));
  // RDNA3 and the RX 9060 XT (gfx1200) measured losses; other targets are unmeasured and keep the staged kernels.
  for (const std::string_view architecture :
       {"", "gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1200", "gfx1200:xnack-", "gfx12010", " gfx1201"})
    assert(!prefers_nexapow_hash_curve_overlap(architecture));
  static_assert(!prefers_nexapow_hash_curve_overlap("gfx1200") && prefers_nexapow_hash_curve_overlap("gfx1201"));
  using mom::amd::prefers_equihash192_7_parent_bin_records;
  for (const std::string_view architecture :
       {"gfx1030", "gfx1030:xnack-", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201:sramecc+"})
    assert(prefers_equihash192_7_parent_bin_records(architecture));
  for (const std::string_view architecture : {"", "gfx906", "gfx90a", "gfx942", "gfx10300", " gfx1030"})
    assert(!prefers_equihash192_7_parent_bin_records(architecture));
}
