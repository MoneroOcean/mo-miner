// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "../../sycl/nvidia-features.h"

#include <cassert>
#include <climits>

int main() {
  using namespace mom::nvidia;
  static_assert(is_gtx_1660_ti_or_super("NVIDIA GeForce GTX 1660 SUPER"));
  static_assert(is_gtx_1660_ti_or_super("GeForce GTX 1660 SUPER"));
  static_assert(!is_gtx_1660_ti_or_super("NVIDIA GeForce RTX 2060 SUPER"));
  static_assert(!is_gtx_1660_ti_or_super("NVIDIA GeForce RTX 2060"));
  static_assert(is_gtx_1660_ti_or_super("NVIDIA GeForce GTX 1660 Ti"));
  static_assert(is_gtx_1660_ti_or_super("GeForce GTX 1660 Ti"));
  static_assert(!is_gtx_1660_ti_or_super("NVIDIA GeForce GTX 1660"));

  static_assert(!pearlhash_shared_panels(50) && !pearlhash_shared_panels(60) && !pearlhash_shared_panels(62));
#if defined(__linux__)
  static_assert(pearlhash_shared_panels(61));
#else
  static_assert(!pearlhash_shared_panels(61));
#endif
  static_assert(pearlhash_shared_panels(70) && pearlhash_shared_panels(75) && pearlhash_shared_panels(80));

  static_assert(octopus_dp4a_gemm(61) && octopus_acpp_native_gemm(61));
  static_assert(!octopus_acpp_native_gemm(0) && !octopus_acpp_native_gemm(60) && !octopus_acpp_native_gemm(62));
  static_assert(octopus_coalesced_walk(86) && has_int8_async_matrix(86));
  static_assert(!octopus_coalesced_walk(0) && !octopus_coalesced_walk(80) && !octopus_coalesced_walk(89));
  static_assert(!octopus_coalesced_walk(120));
  static_assert(octopus_pair_walk(70) && octopus_acpp_native_gemm(70));
  static_assert(!octopus_pair_walk(0) && !octopus_pair_walk(61) && !octopus_pair_walk(72) && !octopus_pair_walk(75));
  static_assert(fishhash_workgroup_64(70) && fishhash_workgroup_64(86) && !fishhash_workgroup_64(0) &&
                !fishhash_workgroup_64(61));
  static_assert(!fishhash_workgroup_64(72) && !fishhash_workgroup_64(75) && !fishhash_workgroup_64(89) &&
                !fishhash_workgroup_64(120));
  static_assert(verthash_register_seek(61) && verthash_register_seek(70) && verthash_register_seek(75));
  static_assert(!verthash_register_seek(0) && !verthash_register_seek(60) && !verthash_register_seek(72));
  static_assert(!verthash_register_seek(80) && !verthash_register_seek(86) && !verthash_register_seek(120));
  static_assert(verthash_line_layout(61) && verthash_line_layout(70) && verthash_line_layout(86) &&
                verthash_line_layout(120));
  static_assert(!verthash_line_layout(0) && !verthash_line_layout(75) && !verthash_line_layout(89) &&
                !verthash_line_layout(121));
  static_assert(nexapow_split_nonce_addition(61) && nexapow_split_nonce_addition(75));
  static_assert(!nexapow_split_nonce_addition(0) && !nexapow_split_nonce_addition(70) &&
                !nexapow_split_nonce_addition(86) && !nexapow_split_nonce_addition(89) &&
                !nexapow_split_nonce_addition(120));
  static_assert(prefers_nexapow_deferred_y(61) && prefers_nexapow_deferred_y(86) && prefers_nexapow_deferred_y(89));
  static_assert(!prefers_nexapow_deferred_y(0) && !prefers_nexapow_deferred_y(70) &&
                !prefers_nexapow_deferred_y(75) && !prefers_nexapow_deferred_y(120));
  static_assert(xelishashv3_nonces_per_sm(70) == 64 && xelishashv3_nonces_per_sm(75) == 128);
  static_assert(xelishashv3_nonces_per_sm(120) == 64 && xelishashv3_nonces_per_sm(61) == 0);
  static_assert(xelishashv3_nonces_per_sm(0) == 0 && xelishashv3_nonces_per_sm(86) == 0);
  static_assert(xelishashv3_nonces_per_sm(89) == 0 && xelishashv3_nonces_per_sm(121) == 0);

  // Only a measured architecture leaves HooHash's defaults; an unknown device never does.
  static_assert(hoohash_tuning(120).runs == 2 && hoohash_tuning(120).jit_options);
  static_assert(hoohash_tuning(0).runs == 1 && !hoohash_tuning(0).jit_options && !hoohash_tuning(-1).jit_options);

  // KawPoW's evict-first DAG loads: the measured SM 7.0 alone, never an unknown device.
  static_assert(kawpow_stream_dag(70) && !kawpow_stream_dag(0) && !kawpow_stream_dag(-1) && !kawpow_stream_dag(61));
  static_assert(!kawpow_stream_dag(72) && !kawpow_stream_dag(75) && !kawpow_stream_dag(80) && !kawpow_stream_dag(120));

  static_assert(etchash_team_search(61).lanes == 8 && etchash_team_search(61).hashes == 2);
  static_assert(etchash_team_search(70).lanes == 4 && etchash_team_search(70).hashes == 1);
  static_assert(!etchash_team_search(0).lanes && !etchash_team_search(60).lanes && !etchash_team_search(75).lanes);

  constexpr int devices[] = {0, 30, 35, 50, 52, 60, 61, 62, 69, 70, 72, 74, 75, 79, 80, 86, 89, 90, 100, 120};
  for (const int sm : devices) {
    assert(has_dp4a(sm) == (sm >= 61));
    assert(has_f16_mma_8x8x4(sm) == (sm >= 70));
    assert(has_int8_mma(sm) == (sm >= 75));
    assert(has_int8_async_matrix(sm) == (sm >= 80));
    // Octopus's DP4A GEMM is SM 6.1 alone; the AdaptiveCpp native route adds the Tensor Core architectures.
    assert(octopus_dp4a_gemm(sm) == (sm == 61));
    assert(!octopus_dp4a_gemm(sm) || has_dp4a(sm));
    assert(octopus_acpp_native_gemm(sm) == (sm == 61 || sm >= 70));
    // The coalesced finish walk is SM 8.6 alone, on the DPC++ worker's int8 MMA route.
    assert(octopus_coalesced_walk(sm) == (sm == 86));
    assert(!octopus_coalesced_walk(sm) || has_int8_async_matrix(sm));
    // Its pair form is SM 7.0 alone, on the AdaptiveCpp worker's Tensor Core route.
    assert(octopus_pair_walk(sm) == (sm == 70));
    assert(!octopus_pair_walk(sm) || octopus_acpp_native_gemm(sm));
    assert(kawpow_stream_dag(sm) == (sm == 70));
    // Etchash's team search: Pascal and Volta only, never SM 7.5 or the DPC++ worker's SM 8.0+; a shape is a
    // dispatched instantiation or none.
    const EtchashTeams teams = etchash_team_search(sm);
    assert(!teams.lanes || (sm >= 61 && sm < 75));
    assert((teams.lanes == 0 && teams.hashes == 0) || (teams.lanes == 8 && teams.hashes == 2) ||
           (teams.lanes == 4 && teams.hashes == 1));
    if (sm) assert(compute_capability(sm / 10, sm % 10) == sm);
    // BeamHash III: SM 8.9 and 12.0 keep their whole-bucket rounds, the DPC++ worker always has the vector seed's
    // form, and an unknown architecture (0) keeps the split rounds.
    for (const bool adaptivecpp : {false, true}) {
      const Beamhash3Shape shape = beamhash3_shape(sm, adaptivecpp);
      if (sm == 0 || sm == 89 || sm == 120) assert(!shape.fine_rounds);
      if (sm == 0 || !adaptivecpp) assert(!shape.vector_seed);
      if (sm == 0 || (!adaptivecpp && sm != 86)) assert(!shape.dir_rounds);
      assert(!(shape.dir_rounds && shape.fine_rounds));
      assert(!shape.thin_level0 || shape.fine_rounds || shape.dir_rounds); // it feeds fine or directory round 1
    }
  }
  static_assert(beamhash3_shape(61, true).fine_rounds && beamhash3_shape(61, true).vector_seed);
  static_assert(beamhash3_shape(75, true).fine_rounds && beamhash3_shape(75, true).vector_seed);
  static_assert(!beamhash3_shape(61, false).fine_rounds && !beamhash3_shape(60, true).fine_rounds);
  static_assert(!beamhash3_shape(70, true).fine_rounds && !beamhash3_shape(70, true).vector_seed); // V100: -10 %
  // The directory rounds, never beside the fine rounds: SM 7.0 on the AdaptiveCpp worker and SM 8.6 on the DPC++
  // worker, whose NVPTX seed is the vector form already.
  static_assert(beamhash3_shape(70, true).dir_rounds && !beamhash3_shape(70, false).dir_rounds);
  static_assert(beamhash3_shape(86, false).dir_rounds && !beamhash3_shape(86, false).fine_rounds &&
                !beamhash3_shape(86, false).vector_seed);
  static_assert(!beamhash3_shape(86, true).fine_rounds && !beamhash3_shape(86, true).dir_rounds);
  static_assert(!beamhash3_shape(61, true).dir_rounds && !beamhash3_shape(75, true).dir_rounds);
  static_assert(beamhash3_shape(61, true).thin_level0 && !beamhash3_shape(75, true).thin_level0 &&
                beamhash3_shape(70, true).thin_level0 && !beamhash3_shape(86, false).thin_level0);
  static_assert(beamhash3_permuted_quarters(75) && !beamhash3_permuted_quarters(61) && !beamhash3_permuted_quarters(0));
  static_assert(!beamhash3_shape(89, false).dir_rounds && !beamhash3_shape(120, false).dir_rounds);
  // cn/gpu expansion: a full warp per group, sixteen lanes on SM 7.0 alone; an unknown device (0) takes the warp.
  static_assert(cn_gpu_expand_lanes(70) == 16 && cn_gpu_expand_lanes(0) == 32 && cn_gpu_expand_lanes(61) == 32);
  static_assert(cn_gpu_expand_lanes(75) == 32 && cn_gpu_expand_lanes(120) == 32);
  static_assert(cn_gpu_banked_aes(89) && cn_gpu_banked_aes(120));
  static_assert(!cn_gpu_banked_aes(0) && !cn_gpu_banked_aes(70) && !cn_gpu_banked_aes(75) && !cn_gpu_banked_aes(86));
  // P100 has FP64 and V100 has Tensor Cores, but neither fact implies Ampere's int8/async ISA.
  assert(!has_dp4a(60));
  assert(has_dp4a(70));
  assert(!has_int8_async_matrix(70));
  assert(!has_int8_async_matrix(75));
  assert(has_int8_async_matrix(80));
  assert(has_int8_async_matrix(120));
  assert(!has_f16_mma_8x8x4(0));
  assert(!has_int8_mma(0));
  assert(!has_f16_mma_8x8x4(-1));
  assert(!has_int8_mma(-1));
  assert(!has_f16_mma_8x8x4(69));
  assert(has_f16_mma_8x8x4(70));
  assert(!has_int8_mma(74));
  assert(has_int8_mma(75));
  assert(!has_dp4a(-1));
  assert(!has_int8_async_matrix(-1));
  assert(compute_capability(0, 0) == 0);
  assert(compute_capability(-1, 0) == 0);
  assert(compute_capability(7, -1) == 0);
  assert(compute_capability(7, 10) == 0);
  assert(compute_capability(INT_MAX, 0) == 0);
  assert(compute_capability(INT_MAX / 10, 7) == INT_MAX);
  assert(compute_capability(INT_MAX / 10, 8) == 0);
  assert(compute_capability((INT_MAX - 9) / 10, 9) > 0);
}
