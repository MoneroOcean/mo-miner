/*
MIT License

Copyright (c) 2026 Vano Chkheidze

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#pragma once

// Source commit: bd39cfbc0802ecd6eb21b7ee3b582a89617d20f0 Source path: src/cuda/include/secp256k1_32_hybrid_final.cuh
// Mechanical adaptation notes:
// - Retains only the 32-bit multiply, square, and reduction logic.
// - Removes device qualifiers and typed wrappers; no unused compatibility APIs
//   remain; field values use eight little-endian uint32_t limbs, below 2^256 but not
//   always below p (canonical() reduces them where limbs leave the field).
// - Applies early-clobber constraints only where a later instruction still
//   consumes an input operand in the same multi-instruction asm block.

#if (defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)

#include <stdint.h>

namespace mom_nexa_field32_hybrid_ptx {
namespace detail {

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define MOM_NEXAPOW_FIELD32_INLINE inline
#elif defined(__clang__) || defined(__GNUC__)
#define MOM_NEXAPOW_FIELD32_INLINE inline __attribute__((always_inline))
#else
#define MOM_NEXAPOW_FIELD32_INLINE inline
#endif

// Expand the full 256-bit product. Each 32x32 product is added to a fixed pair of limbs, (2k, 2k+1) in the "e"
// accumulator when its position is even and (2k+1, 2k+2) in the "o" accumulator when it is odd, so the assembler turns
// every mad.lo/madc.hi pair into one wide multiply-add on a 64-bit register pair, a row of four continues one carry
// chain, and no column accumulator is rotated between products (the Comba form paid an add and register moves per
// product). A chain's carry goes to the next limb of its accumulator, which is still unused or holds at most one
// earlier carry; the two accumulators are added once at the end.
MOM_NEXAPOW_FIELD32_INLINE void mul_256(const uint32_t a[8], const uint32_t b[8], uint32_t t[16]) {
  uint32_t e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, o1, o2, o3, o4, o5, o6, o7,
      o8, o9, o10, o11, o12, o13, o14, o15;
  asm volatile("mul.lo.u32 %0, %8, %9;\n\t"
               "mul.hi.u32 %1, %8, %9;\n\t"
               "mul.lo.u32 %2, %10, %9;\n\t"
               "mul.hi.u32 %3, %10, %9;\n\t"
               "mul.lo.u32 %4, %11, %9;\n\t"
               "mul.hi.u32 %5, %11, %9;\n\t"
               "mul.lo.u32 %6, %12, %9;\n\t"
               "mul.hi.u32 %7, %12, %9;"
               : "=&r"(e0), "=&r"(e1), "=&r"(e2), "=&r"(e3), "=&r"(e4), "=&r"(e5), "=&r"(e6), "=r"(e7)
               : "r"(a[0]), "r"(b[0]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mul.lo.u32 %0, %8, %9;\n\t"
               "mul.hi.u32 %1, %8, %9;\n\t"
               "mul.lo.u32 %2, %10, %9;\n\t"
               "mul.hi.u32 %3, %10, %9;\n\t"
               "mul.lo.u32 %4, %11, %9;\n\t"
               "mul.hi.u32 %5, %11, %9;\n\t"
               "mul.lo.u32 %6, %12, %9;\n\t"
               "mul.hi.u32 %7, %12, %9;"
               : "=&r"(o1), "=&r"(o2), "=&r"(o3), "=&r"(o4), "=&r"(o5), "=&r"(o6), "=&r"(o7), "=r"(o8)
               : "r"(a[1]), "r"(b[0]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, %7;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(o1), "+&r"(o2), "+&r"(o3), "+&r"(o4), "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8),
                 "=r"(o9)
               : "r"(a[0]), "r"(b[1]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, 0;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, 0;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(e2), "+&r"(e3), "+&r"(e4), "+&r"(e5), "+&r"(e6), "+&r"(e7), "=&r"(e8), "=&r"(e9),
                 "=r"(e10)
               : "r"(a[1]), "r"(b[1]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, %7;\n\t"
               "addc.u32 %8, %8, 0;"
               : "+&r"(e2), "+&r"(e3), "+&r"(e4), "+&r"(e5), "+&r"(e6), "+&r"(e7), "+&r"(e8), "+&r"(e9),
                 "+r"(e10)
               : "r"(a[0]), "r"(b[2]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, 0;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(o3), "+&r"(o4), "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8), "+&r"(o9), "=&r"(o10),
                 "=r"(o11)
               : "r"(a[1]), "r"(b[2]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, %7;\n\t"
               "addc.u32 %8, %8, 0;"
               : "+&r"(o3), "+&r"(o4), "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8), "+&r"(o9), "+&r"(o10),
                 "+r"(o11)
               : "r"(a[0]), "r"(b[3]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, 0;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(e4), "+&r"(e5), "+&r"(e6), "+&r"(e7), "+&r"(e8), "+&r"(e9), "+&r"(e10), "=&r"(e11),
                 "=r"(e12)
               : "r"(a[1]), "r"(b[3]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, %7;\n\t"
               "addc.u32 %8, %8, 0;"
               : "+&r"(e4), "+&r"(e5), "+&r"(e6), "+&r"(e7), "+&r"(e8), "+&r"(e9), "+&r"(e10), "+&r"(e11),
                 "+r"(e12)
               : "r"(a[0]), "r"(b[4]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, 0;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8), "+&r"(o9), "+&r"(o10), "+&r"(o11), "=&r"(o12),
                 "=r"(o13)
               : "r"(a[1]), "r"(b[4]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, %7;\n\t"
               "addc.u32 %8, %8, 0;"
               : "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8), "+&r"(o9), "+&r"(o10), "+&r"(o11), "+&r"(o12),
                 "+r"(o13)
               : "r"(a[0]), "r"(b[5]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, 0;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(e6), "+&r"(e7), "+&r"(e8), "+&r"(e9), "+&r"(e10), "+&r"(e11), "+&r"(e12), "=&r"(e13),
                 "=r"(e14)
               : "r"(a[1]), "r"(b[5]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, %7;\n\t"
               "addc.u32 %8, %8, 0;"
               : "+&r"(e6), "+&r"(e7), "+&r"(e8), "+&r"(e9), "+&r"(e10), "+&r"(e11), "+&r"(e12), "+&r"(e13),
                 "+r"(e14)
               : "r"(a[0]), "r"(b[6]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, 0;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(o7), "+&r"(o8), "+&r"(o9), "+&r"(o10), "+&r"(o11), "+&r"(o12), "+&r"(o13), "=&r"(o14),
                 "=r"(o15)
               : "r"(a[1]), "r"(b[6]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %9, %10, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, %10, %1;\n\t"
               "madc.lo.cc.u32 %2, %11, %10, %2;\n\t"
               "madc.hi.cc.u32 %3, %11, %10, %3;\n\t"
               "madc.lo.cc.u32 %4, %12, %10, %4;\n\t"
               "madc.hi.cc.u32 %5, %12, %10, %5;\n\t"
               "madc.lo.cc.u32 %6, %13, %10, %6;\n\t"
               "madc.hi.cc.u32 %7, %13, %10, %7;\n\t"
               "addc.u32 %8, %8, 0;"
               : "+&r"(o7), "+&r"(o8), "+&r"(o9), "+&r"(o10), "+&r"(o11), "+&r"(o12), "+&r"(o13), "+&r"(o14),
                 "+r"(o15)
               : "r"(a[0]), "r"(b[7]), "r"(a[2]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %8, %9, %0;\n\t"
               "madc.hi.cc.u32 %1, %8, %9, %1;\n\t"
               "madc.lo.cc.u32 %2, %10, %9, %2;\n\t"
               "madc.hi.cc.u32 %3, %10, %9, %3;\n\t"
               "madc.lo.cc.u32 %4, %11, %9, %4;\n\t"
               "madc.hi.cc.u32 %5, %11, %9, %5;\n\t"
               "madc.lo.cc.u32 %6, %12, %9, %6;\n\t"
               "madc.hi.u32 %7, %12, %9, 0;"
               : "+&r"(e8), "+&r"(e9), "+&r"(e10), "+&r"(e11), "+&r"(e12), "+&r"(e13), "+&r"(e14), "=r"(e15)
               : "r"(a[1]), "r"(b[7]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("add.cc.u32 %0, %0, %15;\n\t"
               "addc.cc.u32 %1, %1, %16;\n\t"
               "addc.cc.u32 %2, %2, %17;\n\t"
               "addc.cc.u32 %3, %3, %18;\n\t"
               "addc.cc.u32 %4, %4, %19;\n\t"
               "addc.cc.u32 %5, %5, %20;\n\t"
               "addc.cc.u32 %6, %6, %21;\n\t"
               "addc.cc.u32 %7, %7, %22;\n\t"
               "addc.cc.u32 %8, %8, %23;\n\t"
               "addc.cc.u32 %9, %9, %24;\n\t"
               "addc.cc.u32 %10, %10, %25;\n\t"
               "addc.cc.u32 %11, %11, %26;\n\t"
               "addc.cc.u32 %12, %12, %27;\n\t"
               "addc.cc.u32 %13, %13, %28;\n\t"
               "addc.u32 %14, %14, %29;"
               : "+&r"(e1), "+&r"(e2), "+&r"(e3), "+&r"(e4), "+&r"(e5), "+&r"(e6), "+&r"(e7), "+&r"(e8),
                 "+&r"(e9), "+&r"(e10), "+&r"(e11), "+&r"(e12), "+&r"(e13), "+&r"(e14), "+r"(e15)
               : "r"(o1), "r"(o2), "r"(o3), "r"(o4), "r"(o5), "r"(o6), "r"(o7), "r"(o8), "r"(o9), "r"(o10),
                 "r"(o11), "r"(o12), "r"(o13), "r"(o14), "r"(o15));
  t[0] = e0; t[1] = e1; t[2] = e2; t[3] = e3; t[4] = e4; t[5] = e5; t[6] = e6; t[7] = e7; t[8] = e8; t[9] = e9;
  t[10] = e10; t[11] = e11; t[12] = e12; t[13] = e13; t[14] = e14; t[15] = e15;
}

// Subtract a full product from sixteen limbs and return its final borrow as an all-ones mask. The product
// is formed first and subtracted in one borrow chain: interleaving the subtraction column by column needed 64-bit
// borrow arithmetic (about five instructions per limb against one).
MOM_NEXAPOW_FIELD32_INLINE uint32_t sub_mul_256(uint32_t t[16], const uint32_t a[8], const uint32_t b[8]) {
  uint32_t u[16], borrow;
  mul_256(a, b, u);
  asm volatile("sub.cc.u32 %0, %0, %17;\n\t"
               "subc.cc.u32 %1, %1, %18;\n\t"
               "subc.cc.u32 %2, %2, %19;\n\t"
               "subc.cc.u32 %3, %3, %20;\n\t"
               "subc.cc.u32 %4, %4, %21;\n\t"
               "subc.cc.u32 %5, %5, %22;\n\t"
               "subc.cc.u32 %6, %6, %23;\n\t"
               "subc.cc.u32 %7, %7, %24;\n\t"
               "subc.cc.u32 %8, %8, %25;\n\t"
               "subc.cc.u32 %9, %9, %26;\n\t"
               "subc.cc.u32 %10, %10, %27;\n\t"
               "subc.cc.u32 %11, %11, %28;\n\t"
               "subc.cc.u32 %12, %12, %29;\n\t"
               "subc.cc.u32 %13, %13, %30;\n\t"
               "subc.cc.u32 %14, %14, %31;\n\t"
               "subc.cc.u32 %15, %15, %32;\n\t"
               "subc.u32 %16, 0, 0;\n\t"
               : "+&r"(t[0]), "+&r"(t[1]), "+&r"(t[2]), "+&r"(t[3]), "+&r"(t[4]), "+&r"(t[5]), "+&r"(t[6]), "+&r"(t[7]),
                 "+&r"(t[8]), "+&r"(t[9]), "+&r"(t[10]), "+&r"(t[11]), "+&r"(t[12]), "+&r"(t[13]), "+&r"(t[14]),
                 "+&r"(t[15]), "=r"(borrow)
               : "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]), "r"(u[4]), "r"(u[5]), "r"(u[6]), "r"(u[7]), "r"(u[8]),
                 "r"(u[9]), "r"(u[10]), "r"(u[11]), "r"(u[12]), "r"(u[13]), "r"(u[14]), "r"(u[15]));
  return borrow;
}

// Square with every off-diagonal product formed once, on the same fixed limb pairs as mul_256, then one chain adding
// the two accumulators, one doubling the sum and one adding the eight diagonal squares.
MOM_NEXAPOW_FIELD32_INLINE void sqr_256(const uint32_t a[8], uint32_t t[16]) {
  uint32_t e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11,
      o12, o13, o14, t15;
  uint32_t t0 = 0;
  asm volatile("mul.lo.u32 %0, %8, %9;\n\t"
               "mul.hi.u32 %1, %8, %9;\n\t"
               "mul.lo.u32 %2, %10, %9;\n\t"
               "mul.hi.u32 %3, %10, %9;\n\t"
               "mul.lo.u32 %4, %11, %9;\n\t"
               "mul.hi.u32 %5, %11, %9;\n\t"
               "mul.lo.u32 %6, %12, %9;\n\t"
               "mul.hi.u32 %7, %12, %9;"
               : "=&r"(o1), "=&r"(o2), "=&r"(o3), "=&r"(o4), "=&r"(o5), "=&r"(o6), "=&r"(o7), "=r"(o8)
               : "r"(a[1]), "r"(a[0]), "r"(a[3]), "r"(a[5]), "r"(a[7]));
  asm volatile("mul.lo.u32 %0, %6, %7;\n\t"
               "mul.hi.u32 %1, %6, %7;\n\t"
               "mul.lo.u32 %2, %8, %7;\n\t"
               "mul.hi.u32 %3, %8, %7;\n\t"
               "mul.lo.u32 %4, %9, %7;\n\t"
               "mul.hi.u32 %5, %9, %7;"
               : "=&r"(e2), "=&r"(e3), "=&r"(e4), "=&r"(e5), "=&r"(e6), "=r"(e7)
               : "r"(a[2]), "r"(a[0]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %7, %8, %0;\n\t"
               "madc.hi.cc.u32 %1, %7, %8, %1;\n\t"
               "madc.lo.cc.u32 %2, %9, %8, %2;\n\t"
               "madc.hi.cc.u32 %3, %9, %8, %3;\n\t"
               "madc.lo.cc.u32 %4, %10, %8, %4;\n\t"
               "madc.hi.cc.u32 %5, %10, %8, %5;\n\t"
               "addc.u32 %6, 0, 0;"
               : "+&r"(o3), "+&r"(o4), "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8), "=r"(o9)
               : "r"(a[2]), "r"(a[1]), "r"(a[4]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %6, %7, %0;\n\t"
               "madc.hi.cc.u32 %1, %6, %7, %1;\n\t"
               "madc.lo.cc.u32 %2, %8, %7, %2;\n\t"
               "madc.hi.cc.u32 %3, %8, %7, %3;\n\t"
               "madc.lo.cc.u32 %4, %9, %7, 0;\n\t"
               "madc.hi.u32 %5, %9, %7, 0;"
               : "+&r"(e4), "+&r"(e5), "+&r"(e6), "+&r"(e7), "=&r"(e8), "=r"(e9)
               : "r"(a[3]), "r"(a[1]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %6, %7, %0;\n\t"
               "madc.hi.cc.u32 %1, %6, %7, %1;\n\t"
               "madc.lo.cc.u32 %2, %8, %7, %2;\n\t"
               "madc.hi.cc.u32 %3, %8, %7, %3;\n\t"
               "madc.lo.cc.u32 %4, %9, %7, %4;\n\t"
               "madc.hi.u32 %5, %9, %7, 0;"
               : "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8), "+&r"(o9), "=r"(o10)
               : "r"(a[3]), "r"(a[2]), "r"(a[5]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %5, %6, %0;\n\t"
               "madc.hi.cc.u32 %1, %5, %6, %1;\n\t"
               "madc.lo.cc.u32 %2, %7, %6, %2;\n\t"
               "madc.hi.cc.u32 %3, %7, %6, %3;\n\t"
               "addc.u32 %4, 0, 0;"
               : "+&r"(e6), "+&r"(e7), "+&r"(e8), "+&r"(e9), "=r"(e10)
               : "r"(a[4]), "r"(a[2]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %5, %6, %0;\n\t"
               "madc.hi.cc.u32 %1, %5, %6, %1;\n\t"
               "madc.lo.cc.u32 %2, %7, %6, %2;\n\t"
               "madc.hi.cc.u32 %3, %7, %6, %3;\n\t"
               "addc.u32 %4, 0, 0;"
               : "+&r"(o7), "+&r"(o8), "+&r"(o9), "+&r"(o10), "=r"(o11)
               : "r"(a[4]), "r"(a[3]), "r"(a[6]));
  asm volatile("mad.lo.cc.u32 %0, %4, %5, %0;\n\t"
               "madc.hi.cc.u32 %1, %4, %5, %1;\n\t"
               "madc.lo.cc.u32 %2, %6, %5, %2;\n\t"
               "madc.hi.u32 %3, %6, %5, 0;"
               : "+&r"(e8), "+&r"(e9), "+&r"(e10), "=r"(e11)
               : "r"(a[5]), "r"(a[3]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %4, %5, %0;\n\t"
               "madc.hi.cc.u32 %1, %4, %5, %1;\n\t"
               "madc.lo.cc.u32 %2, %6, %5, %2;\n\t"
               "madc.hi.u32 %3, %6, %5, 0;"
               : "+&r"(o9), "+&r"(o10), "+&r"(o11), "=r"(o12)
               : "r"(a[5]), "r"(a[4]), "r"(a[7]));
  asm volatile("mad.lo.cc.u32 %0, %3, %4, %0;\n\t"
               "madc.hi.cc.u32 %1, %3, %4, %1;\n\t"
               "addc.u32 %2, 0, 0;"
               : "+&r"(e10), "+&r"(e11), "=r"(e12)
               : "r"(a[6]), "r"(a[4]));
  asm volatile("mad.lo.cc.u32 %0, %3, %4, %0;\n\t"
               "madc.hi.cc.u32 %1, %3, %4, %1;\n\t"
               "addc.u32 %2, 0, 0;"
               : "+&r"(o11), "+&r"(o12), "=r"(o13)
               : "r"(a[6]), "r"(a[5]));
  asm volatile("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
               "madc.hi.u32 %1, %2, %3, 0;"
               : "+&r"(e12), "=r"(e13)
               : "r"(a[7]), "r"(a[5]));
  asm volatile("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
               "madc.hi.u32 %1, %2, %3, 0;"
               : "+&r"(o13), "=r"(o14)
               : "r"(a[7]), "r"(a[6]));
  // The off-diagonal sum is below 2^511: adding the two halves and doubling cannot carry out of t15.
  asm volatile("add.cc.u32 %0, %0, %14;\n\t"
               "addc.cc.u32 %1, %1, %15;\n\t"
               "addc.cc.u32 %2, %2, %16;\n\t"
               "addc.cc.u32 %3, %3, %17;\n\t"
               "addc.cc.u32 %4, %4, %18;\n\t"
               "addc.cc.u32 %5, %5, %19;\n\t"
               "addc.cc.u32 %6, %6, %20;\n\t"
               "addc.cc.u32 %7, %7, %21;\n\t"
               "addc.cc.u32 %8, %8, %22;\n\t"
               "addc.cc.u32 %9, %9, %23;\n\t"
               "addc.cc.u32 %10, %10, %24;\n\t"
               "addc.cc.u32 %11, %11, %25;\n\t"
               "addc.cc.u32 %12, %12, 0;\n\t"
               "addc.u32 %13, 0, 0;"
               : "+&r"(o2), "+&r"(o3), "+&r"(o4), "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8), "+&r"(o9),
                 "+&r"(o10), "+&r"(o11), "+&r"(o12), "+&r"(o13), "+&r"(o14), "=r"(t15)
               : "r"(e2), "r"(e3), "r"(e4), "r"(e5), "r"(e6), "r"(e7), "r"(e8), "r"(e9), "r"(e10), "r"(e11),
                 "r"(e12), "r"(e13));
  asm volatile("add.cc.u32 %1, %1, %1;\n\t"
               "addc.cc.u32 %2, %2, %2;\n\t"
               "addc.cc.u32 %3, %3, %3;\n\t"
               "addc.cc.u32 %4, %4, %4;\n\t"
               "addc.cc.u32 %5, %5, %5;\n\t"
               "addc.cc.u32 %6, %6, %6;\n\t"
               "addc.cc.u32 %7, %7, %7;\n\t"
               "addc.cc.u32 %8, %8, %8;\n\t"
               "addc.cc.u32 %9, %9, %9;\n\t"
               "addc.cc.u32 %10, %10, %10;\n\t"
               "addc.cc.u32 %11, %11, %11;\n\t"
               "addc.cc.u32 %12, %12, %12;\n\t"
               "addc.cc.u32 %13, %13, %13;\n\t"
               "addc.cc.u32 %14, %14, %14;\n\t"
               "addc.u32 %15, %15, %15;\n\t"
               "mad.lo.cc.u32 %0, %16, %16, %0;\n\t"
               "madc.hi.cc.u32 %1, %16, %16, %1;\n\t"
               "madc.lo.cc.u32 %2, %17, %17, %2;\n\t"
               "madc.hi.cc.u32 %3, %17, %17, %3;\n\t"
               "madc.lo.cc.u32 %4, %18, %18, %4;\n\t"
               "madc.hi.cc.u32 %5, %18, %18, %5;\n\t"
               "madc.lo.cc.u32 %6, %19, %19, %6;\n\t"
               "madc.hi.cc.u32 %7, %19, %19, %7;\n\t"
               "madc.lo.cc.u32 %8, %20, %20, %8;\n\t"
               "madc.hi.cc.u32 %9, %20, %20, %9;\n\t"
               "madc.lo.cc.u32 %10, %21, %21, %10;\n\t"
               "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
               "madc.lo.cc.u32 %12, %22, %22, %12;\n\t"
               "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
               "madc.lo.cc.u32 %14, %23, %23, %14;\n\t"
               "madc.hi.u32 %15, %23, %23, %15;"
               : "+&r"(t0), "+&r"(o1), "+&r"(o2), "+&r"(o3), "+&r"(o4), "+&r"(o5), "+&r"(o6), "+&r"(o7), "+&r"(o8),
                 "+&r"(o9), "+&r"(o10), "+&r"(o11), "+&r"(o12), "+&r"(o13), "+&r"(o14), "+r"(t15)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]));
  t[0] = t0; t[1] = o1; t[2] = o2; t[3] = o3; t[4] = o4; t[5] = o5; t[6] = o6; t[7] = o7; t[8] = o8; t[9] = o9;
  t[10] = o10; t[11] = o11; t[12] = o12; t[13] = o13; t[14] = o14; t[15] = t15;
}

// Fold the wide product by p = 2^256 - 2^32 - 977 on the same fixed limb pairs as the product, to a value below 2^256.
MOM_NEXAPOW_FIELD32_INLINE void reduce_512_to_256_32(uint32_t t32[16], uint32_t r[8]) {
  uint32_t t0 = t32[0], t1 = t32[1], t2 = t32[2], t3 = t32[3], t4 = t32[4], t5 = t32[5], t6 = t32[6], t7 = t32[7];
  uint32_t t8 = t32[8], t9 = t32[9], t10 = t32[10], t11 = t32[11], t12 = t32[12], t13 = t32[13], t14 = t32[14];
  uint32_t t15 = t32[15], high0, high1;

  // 2^256 = 2^32 + 977 (mod p). The low half takes the even high limbs times 977 on its limb pairs (0,1) ... (6,7).
  asm volatile("mad.lo.cc.u32 %0, %9, 977, %0;\n\t"
               "madc.hi.cc.u32 %1, %9, 977, %1;\n\t"
               "madc.lo.cc.u32 %2, %10, 977, %2;\n\t"
               "madc.hi.cc.u32 %3, %10, 977, %3;\n\t"
               "madc.lo.cc.u32 %4, %11, 977, %4;\n\t"
               "madc.hi.cc.u32 %5, %11, 977, %5;\n\t"
               "madc.lo.cc.u32 %6, %12, 977, %6;\n\t"
               "madc.hi.cc.u32 %7, %12, 977, %7;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7), "=r"(high0)
               : "r"(t8), "r"(t10), "r"(t12), "r"(t14));
  // The high half times 2^32 already lies on the pairs (1,2) ... (7,8); the odd high limbs times 977 join it there.
  asm volatile("mad.lo.cc.u32 %0, %1, 977, %0;\n\t"
               "madc.hi.cc.u32 %1, %1, 977, %1;\n\t"
               "madc.lo.cc.u32 %2, %3, 977, %2;\n\t"
               "madc.hi.cc.u32 %3, %3, 977, %3;\n\t"
               "madc.lo.cc.u32 %4, %5, 977, %4;\n\t"
               "madc.hi.cc.u32 %5, %5, 977, %5;\n\t"
               "madc.lo.cc.u32 %6, %7, 977, %6;\n\t"
               "madc.hi.cc.u32 %7, %7, 977, %7;\n\t"
               "addc.u32 %8, 0, 0;"
               : "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12), "+&r"(t13), "+&r"(t14), "+&r"(t15),
                 "=r"(high1));
  asm volatile("add.cc.u32 %0, %0, %9;\n\t"
               "addc.cc.u32 %1, %1, %10;\n\t"
               "addc.cc.u32 %2, %2, %11;\n\t"
               "addc.cc.u32 %3, %3, %12;\n\t"
               "addc.cc.u32 %4, %4, %13;\n\t"
               "addc.cc.u32 %5, %5, %14;\n\t"
               "addc.cc.u32 %6, %6, %15;\n\t"
               "addc.cc.u32 %7, %7, %16;\n\t"
               "addc.u32 %8, %8, 0;"
               : "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7), "+&r"(high0), "+r"(high1)
               : "r"(t8), "r"(t9), "r"(t10), "r"(t11), "r"(t12), "r"(t13), "r"(t14), "r"(t15));

  // What is left above 2^256, high1:high0 <= 2^32 + 977, folds once more as a three-limb multiple of 2^32 + 977.
  uint32_t ek0, ek1, ek2;
  asm volatile("mul.lo.u32 %0, %3, 977;\n\t"
               "mul.hi.u32 %1, %3, 977;\n\t"
               "mad.lo.u32 %1, %4, 977, %1;\n\t"
               "add.cc.u32 %1, %1, %3;\n\t"
               "addc.u32 %2, %4, 0;"
               : "=&r"(ek0), "=&r"(ek1), "=r"(ek2)
               : "r"(high0), "r"(high1));

  // Add the second fold, below 2^75, to limbs 0..2. A carry out of limb 2 (ek2 < 2^11, so about 2^-21 of the folds)
  // takes the rare path; otherwise limbs 3..7 keep their values. The result is below 2^256 but not always below p
  // (about 2^-192 of the results): every operation here accepts such values and canonical() runs where limbs leave
  // the field.
  uint32_t carry;
  asm volatile("add.cc.u32 %0, %0, %4;\n\t"
               "addc.cc.u32 %1, %1, %5;\n\t"
               "addc.cc.u32 %2, %2, %6;\n\t"
               "addc.u32 %3, 0, 0;"
               : "+&r"(t0), "+&r"(t1), "+&r"(t2), "=r"(carry)
               : "r"(ek0), "r"(ek1), "r"(ek2));
  if (__builtin_expect(carry != 0u, 0)) {
    uint32_t final_carry;
    asm volatile("add.cc.u32 %0, %0, 1;\n\t"
                 "addc.cc.u32 %1, %1, 0;\n\t"
                 "addc.cc.u32 %2, %2, 0;\n\t"
                 "addc.cc.u32 %3, %3, 0;\n\t"
                 "addc.cc.u32 %4, %4, 0;\n\t"
                 "addc.u32 %5, 0, 0;"
                 : "+&r"(t3), "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7), "=r"(final_carry));
    // A carry out of 2^256 leaves a sum below 2^75: adding 2^256 mod p = 2^32 + 977 stays within limbs 0..2.
    if (final_carry) {
      asm volatile("add.cc.u32 %0, %0, 977;\n\t"
                   "addc.cc.u32 %1, %1, 1;\n\t"
                   "addc.u32 %2, %2, 0;"
                   : "+&r"(t0), "+&r"(t1), "+r"(t2));
    }
  }
  r[0] = t0;
  r[1] = t1;
  r[2] = t2;
  r[3] = t3;
  r[4] = t4;
  r[5] = t5;
  r[6] = t6;
  r[7] = t7;
}

MOM_NEXAPOW_FIELD32_INLINE void field_mul_hybrid(const uint32_t a[8], const uint32_t b[8], uint32_t r[8]) {
  uint32_t t32[16];
  mul_256(a, b, t32);
  reduce_512_to_256_32(t32, r);
}

// Reduce a*b-c*d after the wide-product subtraction, correcting its borrow modulo p.
MOM_NEXAPOW_FIELD32_INLINE void field_mul_sub_mul_hybrid(const uint32_t a[8], const uint32_t b[8], const uint32_t c[8],
                                                         const uint32_t d[8], uint32_t r[8]) {
  uint32_t t[16];
  mul_256(a, b, t);
  const uint32_t underflow = sub_mul_256(t, c, d);
  reduce_512_to_256_32(t, r);
  // On an underflow r holds (a*b - c*d + 2^512) mod p: subtract 2^512 mod p = 0x1_000007a2_000e90a1 from limbs 0..2.
  // That borrows past limb 2 only when r is below 2^65 (rare); there the borrow goes on through limb 7 and a borrow
  // out of limb 7 adds p back.
  uint32_t carry;
  asm volatile("sub.cc.u32 %0, %0, %4;\n\t"
               "subc.cc.u32 %1, %1, %5;\n\t"
               "subc.cc.u32 %2, %2, %6;\n\t"
               "subc.u32 %3, 0, 0;"
               : "+&r"(r[0]), "+&r"(r[1]), "+&r"(r[2]), "=r"(carry)
               : "r"(underflow & 0xe90a1u), "r"(underflow & 0x7a2u), "r"(underflow & 1u));
  if (__builtin_expect(carry != 0u, 0)) {
    uint32_t borrow;
    asm volatile("sub.cc.u32 %0, %0, 1;\n\t"
                 "subc.cc.u32 %1, %1, 0;\n\t"
                 "subc.cc.u32 %2, %2, 0;\n\t"
                 "subc.cc.u32 %3, %3, 0;\n\t"
                 "subc.cc.u32 %4, %4, 0;\n\t"
                 "subc.u32 %5, 0, 0;"
                 : "+&r"(r[3]), "+&r"(r[4]), "+&r"(r[5]), "+&r"(r[6]), "+&r"(r[7]), "=r"(borrow));
    const uint32_t p0 = borrow & 977u, p1 = borrow & 1u;
    asm volatile("sub.cc.u32 %0, %0, %8;\n\t"
                 "subc.cc.u32 %1, %1, %9;\n\t"
                 "subc.cc.u32 %2, %2, 0;\n\t"
                 "subc.cc.u32 %3, %3, 0;\n\t"
                 "subc.cc.u32 %4, %4, 0;\n\t"
                 "subc.cc.u32 %5, %5, 0;\n\t"
                 "subc.cc.u32 %6, %6, 0;\n\t"
                 "subc.u32 %7, %7, 0;\n\t"
                 : "+&r"(r[0]), "+&r"(r[1]), "+&r"(r[2]), "+&r"(r[3]), "+&r"(r[4]), "+&r"(r[5]), "+&r"(r[6]),
                   "+r"(r[7])
                 : "r"(p0), "r"(p1));
  }
}

MOM_NEXAPOW_FIELD32_INLINE void field_sqr_hybrid(const uint32_t a[8], uint32_t r[8]) {
  uint32_t t32[16];
  sqr_256(a, t32);
  reduce_512_to_256_32(t32, r);
}

} // namespace detail

// Bring a value below 2^256 into [0, p): subtract p from the top 2^32 + 977 values by adding its complement.
MOM_NEXAPOW_FIELD32_INLINE void canonical(uint32_t v[8]) {
  if (__builtin_expect(v[7] == 0xffffffffu && v[6] == 0xffffffffu && v[5] == 0xffffffffu && v[4] == 0xffffffffu &&
                           v[3] == 0xffffffffu && v[2] == 0xffffffffu &&
                           (v[1] == 0xffffffffu || (v[1] == 0xfffffffeu && v[0] >= 0xfffffc2fu)),
                       0)) {
    asm volatile("add.cc.u32 %0, %0, 977;\n\t"
                 "addc.cc.u32 %1, %1, 1;\n\t"
                 "addc.cc.u32 %2, %2, 0;\n\t"
                 "addc.cc.u32 %3, %3, 0;\n\t"
                 "addc.cc.u32 %4, %4, 0;\n\t"
                 "addc.cc.u32 %5, %5, 0;\n\t"
                 "addc.cc.u32 %6, %6, 0;\n\t"
                 "addc.u32 %7, %7, 0;"
                 : "+&r"(v[0]), "+&r"(v[1]), "+&r"(v[2]), "+&r"(v[3]), "+&r"(v[4]), "+&r"(v[5]), "+&r"(v[6]), "+r"(v[7]));
  }
}

MOM_NEXAPOW_FIELD32_INLINE void mul(uint32_t out[8], const uint32_t lhs[8], const uint32_t rhs[8]) {
  detail::field_mul_hybrid(lhs, rhs, out);
}

MOM_NEXAPOW_FIELD32_INLINE void square(uint32_t out[8], const uint32_t value[8]) {
  detail::field_sqr_hybrid(value, out);
}

// Subtract field values below 2^256 and add p on underflow.
MOM_NEXAPOW_FIELD32_INLINE void sub(uint32_t out[8], const uint32_t lhs[8], const uint32_t rhs[8]) {
  uint32_t borrow;
  asm volatile("sub.cc.u32 %0, %9, %17;\n\t"
               "subc.cc.u32 %1, %10, %18;\n\t"
               "subc.cc.u32 %2, %11, %19;\n\t"
               "subc.cc.u32 %3, %12, %20;\n\t"
               "subc.cc.u32 %4, %13, %21;\n\t"
               "subc.cc.u32 %5, %14, %22;\n\t"
               "subc.cc.u32 %6, %15, %23;\n\t"
               "subc.cc.u32 %7, %16, %24;\n\t"
               "subc.u32 %8, 0, 0;\n\t"
               : "=&r"(out[0]), "=&r"(out[1]), "=&r"(out[2]), "=&r"(out[3]), "=&r"(out[4]), "=&r"(out[5]),
                 "=&r"(out[6]), "=&r"(out[7]), "=r"(borrow)
               : "r"(lhs[0]), "r"(lhs[1]), "r"(lhs[2]), "r"(lhs[3]), "r"(lhs[4]), "r"(lhs[5]), "r"(lhs[6]), "r"(lhs[7]),
                 "r"(rhs[0]), "r"(rhs[1]), "r"(rhs[2]), "r"(rhs[3]), "r"(rhs[4]), "r"(rhs[5]), "r"(rhs[6]),
                 "r"(rhs[7]));
  // On a borrow add p, i.e. subtract 2^32 + 977 from the wrapped difference, which is then at least 2^256 - p + 1: the
  // subtraction borrows past limb 1 only when limbs 0..1 hold less than 2^32 + 977 (about 2^-32 of the borrows), and
  // that rare case finishes the borrow through limbs 2..7.
  uint32_t carry;
  asm volatile("sub.cc.u32 %0, %0, %3;\n\t"
               "subc.cc.u32 %1, %1, %4;\n\t"
               "subc.u32 %2, 0, 0;"
               : "+&r"(out[0]), "+&r"(out[1]), "=r"(carry)
               : "r"(borrow & 977u), "r"(borrow & 1u));
  if (__builtin_expect(carry != 0u, 0)) {
    uint32_t wrapped;
    asm volatile("sub.cc.u32 %0, %0, 1;\n\t"
                 "subc.cc.u32 %1, %1, 0;\n\t"
                 "subc.cc.u32 %2, %2, 0;\n\t"
                 "subc.cc.u32 %3, %3, 0;\n\t"
                 "subc.cc.u32 %4, %4, 0;\n\t"
                 "subc.cc.u32 %5, %5, 0;\n\t"
                 "subc.u32 %6, 0, 0;"
                 : "+&r"(out[2]), "+&r"(out[3]), "+&r"(out[4]), "+&r"(out[5]), "+&r"(out[6]), "+&r"(out[7]), "=r"(wrapped));
    // Only a subtrahend above lhs + p (not canonical) wraps again: add p once more.
    if (wrapped) {
      asm volatile("sub.cc.u32 %0, %0, 977;\n\t"
                   "subc.cc.u32 %1, %1, 1;\n\t"
                   "subc.cc.u32 %2, %2, 0;\n\t"
                   "subc.cc.u32 %3, %3, 0;\n\t"
                   "subc.cc.u32 %4, %4, 0;\n\t"
                   "subc.cc.u32 %5, %5, 0;\n\t"
                   "subc.cc.u32 %6, %6, 0;\n\t"
                   "subc.u32 %7, %7, 0;"
                   : "+&r"(out[0]), "+&r"(out[1]), "+&r"(out[2]), "+&r"(out[3]), "+&r"(out[4]), "+&r"(out[5]),
                     "+&r"(out[6]), "+r"(out[7]));
    }
  }
}

MOM_NEXAPOW_FIELD32_INLINE void mul_sub_mul(uint32_t out[8], const uint32_t a[8], const uint32_t b[8],
                                            const uint32_t c[8], const uint32_t d[8]) {
  detail::field_mul_sub_mul_hybrid(a, b, c, d, out);
}

} // namespace mom_nexa_field32_hybrid_ptx

#undef MOM_NEXAPOW_FIELD32_INLINE
#endif
