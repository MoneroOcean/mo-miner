// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "../../sycl/pearlhash/esimd-route.h"

#include "test-common.h"
#include <tuple>

int main() {
  const std::tuple<const char*, bool, bool, bool, bool, unsigned, bool> cases[] = {
      {"Intel Level Zero width8", true, true, true, true, 8u, true},
      {"Intel Level Zero width16", true, true, true, true, 16u, true},
      {"Intel OpenCL width8 opted in", true, true, true, true, 8u, true},
      {"Intel OpenCL width16 opted in", true, true, true, true, 16u, true},
      {"Intel OpenCL without opt-in", true, false, true, true, 8u, false},
      {"AMD OpenCL forced override", true, true, true, false, 16u, false},
      {"CPU forced override", true, true, false, true, 8u, false},
      {"integrated GPU forced override", true, true, false, true, 16u, false},
      {"missing Intel matrix capability", true, true, true, false, 8u, false},
      {"unknown or failed DPAS query", true, true, true, true, 0u, false},
      {"unsupported DPAS width4", true, true, true, true, 4u, false},
      {"unsupported DPAS width32", true, true, true, true, 32u, false},
      {"unsupported backend forced override", true, false, true, true, 16u, false},
      {"generic SYCL request width8", false, true, true, true, 8u, false},
      {"generic SYCL request width16", false, true, true, true, 16u, false}};
  for (const auto& [name, tuned, supported, discrete, matrix, width, expected] : cases)
    if (pearlhash_esimd_route(tuned, supported, discrete, matrix, width) != expected)
      return test::failure("PearlHash ESIMD routing mismatch: %s\n", name);

  const std::tuple<const char*, bool, unsigned, bool, int, bool> paired[] = {
      {"DG2 P128", true, 8u, true, 128, true},
      {"DG2 P256", true, 8u, true, 256, true},
      {"B580 width16 unchanged", true, 16u, false, 128, false},
      {"width16 even if mislabeled DG2", true, 16u, true, 256, false},
      {"unknown architecture", true, 8u, false, 128, false},
      {"failed width query", true, 0u, true, 128, false},
      {"portable backend", false, 8u, true, 128, false},
      {"unqualified OpenCL retains ordinary", false, 8u, true, 128, false},
      {"CPU or integrated GPU", false, 8u, false, 256, false},
      {"rank512 retains ordinary DPAS", true, 8u, true, 512, false},
      {"rank1024 retains ordinary DPAS", true, 8u, true, 1024, false},
      {"rank0", true, 8u, true, 0, false},
      {"negative rank", true, 8u, true, -1, false},
      {"malformed rank", true, 8u, true, 129, false}};
  for (const auto& [name, allowed, width, dg2, rank, expected] : paired)
    if (pearlhash_dpasw_route(allowed, width, dg2, rank) != expected)
      return test::failure("PearlHash DPASW routing mismatch: %s\n", name);

  const std::tuple<unsigned, int, int, bool> wide[] = {
      {16u, 128, 131072, true},  {16u, 128, 192, true},    {16u, 128, 160, false},
      {16u, 128, 0, false},      {16u, 128, -64, false},   {16u, 256, 131072, false},
      {16u, 512, 131072, false}, {8u, 128, 131072, false}, {0u, 128, 131072, false}};
  for (const auto& [width, rank, columns, expected] : wide)
    if (pearlhash_wide_pipeline_route(width, rank, columns) != expected)
      return test::failure("PearlHash wide pipeline routing mismatch: width=%u rank=%d n=%d\n", width, rank, columns);

  // Stripes hold about 8 MiB of A rows: 256 rows per work-group strip, K bytes per row.
  static_assert(pearlhash_esimd_strips(2048) == 16 && pearlhash_esimd_strips(4096) == 8 &&
                pearlhash_esimd_strips(8192) == 4 && pearlhash_esimd_strips(65536) == 1);
  constexpr unsigned group_rows = pearlhash_esimd_group_rows, group_columns = pearlhash_esimd_group_columns;
  for (const unsigned strips : {1u, 4u, 8u, 16u}) {
    for (const unsigned rows : {strips * group_rows, 3 * strips * group_rows})
      for (const unsigned columns : {group_columns, 2 * group_columns, 64u}) {
        std::vector<bool> seen(rows * columns);
        for (unsigned wi = 0; wi < rows * columns; ++wi) {
          unsigned row, column;
          pearlhash_esimd_stripe_position(wi, columns, strips, row, column);
          if (row >= rows || column >= columns || seen[row * columns + column])
            return test::failure("PearlHash striped traversal is not a bijection\n");
          seen[row * columns + column] = true;
          // Each work-group is one aligned rectangle, so its threads share A bands and B banks.
          unsigned first_row, first_column;
          const unsigned group = group_rows * group_columns;
          pearlhash_esimd_stripe_position(wi / group * group, columns, strips, first_row, first_column);
          if (first_row % group_rows || first_column % group_columns || row - first_row != wi % group / group_columns ||
              column - first_column != wi % group % group_columns)
            return test::failure("PearlHash striped work-group is not an aligned rectangle\n");
        }
      }
  }
  std::puts("PearlHash ESIMD routing and striped traversal host tests passed");
}
