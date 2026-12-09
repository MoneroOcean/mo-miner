// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "../../sycl/amd-features.h"

#include <cassert>
#include <initializer_list>
#include <string_view>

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
  static_assert(int8_dot4_kind("gfx1030") == 1 && int8_dot4_kind("gfx1100") == 2 && !int8_dot4_kind("gfx1010") &&
                int8_dot4_kind("gfx1300") == -1);
}
