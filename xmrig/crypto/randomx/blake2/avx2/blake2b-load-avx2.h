#ifndef BLAKE2_AVX2_BLAKE2B_LOAD_AVX2_H
#define BLAKE2_AVX2_BLAKE2B_LOAD_AVX2_H

/* Each m holds the same two message words in both 128-bit lanes.
 * L and H select the first and second word of each argument, in result
 * order. Join one pair from each lane for the four parallel G calls. */
#define PAIR_LL(a, b) _mm256_unpacklo_epi64((a), (b))
#define PAIR_HH(a, b) _mm256_unpackhi_epi64((a), (b))
#define PAIR_LH(a, b) _mm256_blend_epi32((b), (a), 0x33)
#define PAIR_HL(a, b) _mm256_alignr_epi8((b), (a), 8)
#define PAIR_SWAP(a)  _mm256_shuffle_epi32((a), _MM_SHUFFLE(1, 0, 3, 2))

#define JOIN_PAIRS(out, lo, hi) do { \
  const __m256i low = (lo); \
  const __m256i high = (hi); \
  (out) = _mm256_blend_epi32(low, high, 0xF0); \
} while(0)

#define BLAKE2B_MSG_0_1(out) JOIN_PAIRS(out, PAIR_LL(m0, m1), PAIR_LL(m2, m3))
#define BLAKE2B_MSG_0_2(out) JOIN_PAIRS(out, PAIR_HH(m0, m1), PAIR_HH(m2, m3))
#define BLAKE2B_MSG_0_3(out) JOIN_PAIRS(out, PAIR_LL(m7, m4), PAIR_LL(m5, m6))
#define BLAKE2B_MSG_0_4(out) JOIN_PAIRS(out, PAIR_HH(m7, m4), PAIR_HH(m5, m6))

#define BLAKE2B_MSG_1_1(out) JOIN_PAIRS(out, PAIR_LL(m7, m2), PAIR_HH(m4, m6))
#define BLAKE2B_MSG_1_2(out) JOIN_PAIRS(out, PAIR_LL(m5, m4), PAIR_HL(m7, m3))
#define BLAKE2B_MSG_1_3(out) JOIN_PAIRS(out, PAIR_HH(m2, m0), PAIR_LH(m0, m5))
#define BLAKE2B_MSG_1_4(out) JOIN_PAIRS(out, PAIR_HL(m1, m6), PAIR_LH(m1, m3))

#define BLAKE2B_MSG_2_1(out) JOIN_PAIRS(out, PAIR_HL(m5, m6), PAIR_HH(m2, m7))
#define BLAKE2B_MSG_2_2(out) JOIN_PAIRS(out, PAIR_LL(m4, m0), PAIR_LH(m1, m6))
#define BLAKE2B_MSG_2_3(out) JOIN_PAIRS(out, PAIR_HL(m4, m5), PAIR_HH(m1, m3))
#define BLAKE2B_MSG_2_4(out) JOIN_PAIRS(out, PAIR_LL(m2, m7), PAIR_LH(m3, m0))

#define BLAKE2B_MSG_3_1(out) JOIN_PAIRS(out, PAIR_HH(m3, m1), PAIR_HH(m6, m5))
#define BLAKE2B_MSG_3_2(out) JOIN_PAIRS(out, PAIR_HH(m4, m0), PAIR_LL(m6, m7))
#define BLAKE2B_MSG_3_3(out) JOIN_PAIRS(out, PAIR_HL(m7, m1), PAIR_SWAP(m2))
#define BLAKE2B_MSG_3_4(out) JOIN_PAIRS(out, PAIR_LL(m4, m3), PAIR_LL(m5, m0))

#define BLAKE2B_MSG_4_1(out) JOIN_PAIRS(out, PAIR_HH(m4, m2), PAIR_LL(m1, m5))
#define BLAKE2B_MSG_4_2(out) JOIN_PAIRS(out, PAIR_LH(m0, m3), PAIR_LH(m2, m7))
#define BLAKE2B_MSG_4_3(out) JOIN_PAIRS(out, PAIR_HL(m1, m7), PAIR_HL(m5, m3))
#define BLAKE2B_MSG_4_4(out) JOIN_PAIRS(out, PAIR_HH(m6, m0), PAIR_LL(m6, m4))

#define BLAKE2B_MSG_5_1(out) JOIN_PAIRS(out, PAIR_LL(m1, m3), PAIR_LL(m0, m4))
#define BLAKE2B_MSG_5_2(out) JOIN_PAIRS(out, PAIR_LL(m6, m5), PAIR_HH(m5, m1))
#define BLAKE2B_MSG_5_3(out) JOIN_PAIRS(out, PAIR_HL(m0, m2), PAIR_HH(m3, m7))
#define BLAKE2B_MSG_5_4(out) JOIN_PAIRS(out, PAIR_HH(m4, m6), PAIR_HL(m2, m7))

#define BLAKE2B_MSG_6_1(out) JOIN_PAIRS(out, PAIR_LH(m6, m0), PAIR_LL(m7, m2))
#define BLAKE2B_MSG_6_2(out) JOIN_PAIRS(out, PAIR_HH(m2, m7), PAIR_HL(m6, m5))
#define BLAKE2B_MSG_6_3(out) JOIN_PAIRS(out, PAIR_LL(m4, m0), PAIR_LH(m3, m4))
#define BLAKE2B_MSG_6_4(out) JOIN_PAIRS(out, PAIR_HH(m5, m3), PAIR_SWAP(m1))

#define BLAKE2B_MSG_7_1(out) JOIN_PAIRS(out, PAIR_HH(m6, m3), PAIR_LH(m6, m1))
#define BLAKE2B_MSG_7_2(out) JOIN_PAIRS(out, PAIR_HL(m5, m7), PAIR_HH(m0, m4))
#define BLAKE2B_MSG_7_3(out) JOIN_PAIRS(out, PAIR_LH(m1, m2), PAIR_HL(m7, m4))
#define BLAKE2B_MSG_7_4(out) JOIN_PAIRS(out, PAIR_LL(m5, m0), PAIR_LL(m2, m3))

#define BLAKE2B_MSG_8_1(out) JOIN_PAIRS(out, PAIR_LL(m3, m7), PAIR_HL(m5, m0))
#define BLAKE2B_MSG_8_2(out) JOIN_PAIRS(out, PAIR_HH(m7, m4), PAIR_HL(m1, m4))
#define BLAKE2B_MSG_8_3(out) JOIN_PAIRS(out, PAIR_LL(m5, m6), PAIR_HH(m6, m0))
#define BLAKE2B_MSG_8_4(out) JOIN_PAIRS(out, PAIR_HL(m2, m1), PAIR_HL(m3, m2))

#define BLAKE2B_MSG_9_1(out) JOIN_PAIRS(out, PAIR_LL(m5, m4), PAIR_HH(m3, m0))
#define BLAKE2B_MSG_9_2(out) JOIN_PAIRS(out, PAIR_LL(m1, m2), PAIR_LH(m3, m2))
#define BLAKE2B_MSG_9_3(out) JOIN_PAIRS(out, PAIR_HH(m6, m7), PAIR_HH(m4, m1))
#define BLAKE2B_MSG_9_4(out) JOIN_PAIRS(out, PAIR_LH(m0, m5), PAIR_LL(m7, m6))

#endif
