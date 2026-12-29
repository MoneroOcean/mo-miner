#pragma once

#include "../../sycl/equihash-core.h"
#include "hex-fixture.h"

// Check a known proof, reverse its first sibling pair, restore canonical order and finally corrupt one byte.
template <typename Spec>
int check_proof(const std::uint8_t (&header)[Spec::header_length],
                const std::uint8_t (&solution)[Spec::solution_length], int order_failure) {
  if (!mom_equihash::verify_solution<Spec>(header, solution)) return 1;
  std::uint32_t indices[Spec::proof_indices];
  std::uint8_t encoded[Spec::solution_length];
  mom_equihash::decode_indices<Spec>(solution, indices);
  std::swap(indices[0], indices[1]);
  mom_equihash::encode_indices<Spec>(indices, encoded);
  if (mom_equihash::verify_solution<Spec>(header, encoded)) return order_failure;
  std::swap(indices[0], indices[1]);
  mom_equihash::encode_indices<Spec>(indices, encoded);
  if (!std::equal(std::begin(encoded), std::end(encoded), solution) ||
      !mom_equihash::verify_solution<Spec>(header, encoded))
    return order_failure + 1;
  encoded[0] ^= 0x80;
  return mom_equihash::verify_solution<Spec>(header, encoded) ? order_failure + 2 : 0;
}
