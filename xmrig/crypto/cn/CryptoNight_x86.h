/* XMRig
 * Copyright 2010      Jeff Garzik <jgarzik@pobox.com>
 * Copyright 2012-2014 pooler      <pooler@litecoinpool.org>
 * Copyright 2014      Lucas Jones <https://github.com/lucasjones>
 * Copyright 2014-2016 Wolf9466    <https://github.com/OhGodAPet>
 * Copyright 2016      Jay D Dee   <jayddee246@gmail.com>
 * Copyright 2017-2019 XMR-Stak    <https://github.com/fireice-uk>, <https://github.com/psychocrypt>
 * Copyright 2018      Lee Clagett <https://github.com/vtnerd>
 * Copyright 2018-2020 SChernykh   <https://github.com/SChernykh>
 * Copyright 2016-2020 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
 *
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef XMRIG_CRYPTONIGHT_X86_H
#define XMRIG_CRYPTONIGHT_X86_H


#ifdef __GNUC__
#   include <x86intrin.h>
#else
#   include <intrin.h>
#   define __restrict__ __restrict
#endif


#include <cstring>

#include "base/tools/cryptonote/umul128.h"
#include "base/crypto/keccak.h"
#include "crypto/cn/CnAlgo.h"
#include "crypto/cn/CnHash.h"
#include "crypto/cn/CryptoNight.h"
#include "crypto/cn/soft_aes.h"


extern "C"
{
#include "crypto/cn/c_groestl.h"
#include "crypto/cn/c_blake256.h"
#include "crypto/cn/c_jh.h"
#include "crypto/cn/c_skein.h"
}


#ifndef NOINLINE
#   ifdef __GNUC__
#       define NOINLINE __attribute__ ((noinline))
#   elif defined(_MSC_VER)
#       define NOINLINE __declspec(noinline)
#   else
#       define NOINLINE
#   endif
#endif

#ifndef FORCEINLINE
#   ifdef __GNUC__
#       define FORCEINLINE __attribute__ ((always_inline)) inline
#   elif defined(_MSC_VER)
#       define FORCEINLINE __forceinline
#   else
#       define FORCEINLINE inline
#   endif
#endif

static inline void do_blake_hash(const uint8_t *input, size_t len, uint8_t *output) {
    blake256_hash(output, input, len);
}


static inline void do_groestl_hash(const uint8_t *input, size_t len, uint8_t *output) {
    groestl(input, len * 8, output);
}


static inline void do_jh_hash(const uint8_t *input, size_t len, uint8_t *output) {
    jh_hash(32 * 8, input, 8 * len, output);
}


static inline void do_skein_hash(const uint8_t *input, size_t len, uint8_t *output) {
    xmr_skein(input, output);
}


void (* const extra_hashes[4])(const uint8_t *, size_t, uint8_t *) = {do_blake_hash, do_groestl_hash, do_jh_hash, do_skein_hash};


// This will shift and xor tmp1 into itself as 4 32-bit vals such as
// sl_xor(a1 a2 a3 a4) = a1 (a2^a1) (a3^a2^a1) (a4^a3^a2^a1)
static inline __m128i sl_xor(__m128i tmp1)
{
    __m128i tmp4;
    tmp4 = _mm_slli_si128(tmp1, 0x04);
    tmp1 = _mm_xor_si128(tmp1, tmp4);
    tmp4 = _mm_slli_si128(tmp4, 0x04);
    tmp1 = _mm_xor_si128(tmp1, tmp4);
    tmp4 = _mm_slli_si128(tmp4, 0x04);
    tmp1 = _mm_xor_si128(tmp1, tmp4);
    return tmp1;
}


template<uint8_t rcon>
static inline void aes_genkey_sub(__m128i* xout0, __m128i* xout2)
{
    __m128i xout1 = _mm_aeskeygenassist_si128(*xout2, rcon);
    xout1  = _mm_shuffle_epi32(xout1, 0xFF); // see PSHUFD, set all elems to 4th elem
    *xout0 = sl_xor(*xout0);
    *xout0 = _mm_xor_si128(*xout0, xout1);
    xout1  = _mm_aeskeygenassist_si128(*xout0, 0x00);
    xout1  = _mm_shuffle_epi32(xout1, 0xAA); // see PSHUFD, set all elems to 3rd elem
    *xout2 = sl_xor(*xout2);
    *xout2 = _mm_xor_si128(*xout2, xout1);
}


template<uint8_t rcon>
static inline void soft_aes_genkey_sub(__m128i* xout0, __m128i* xout2)
{
    __m128i xout1 = soft_aeskeygenassist<rcon>(*xout2);
    xout1  = _mm_shuffle_epi32(xout1, 0xFF); // see PSHUFD, set all elems to 4th elem
    *xout0 = sl_xor(*xout0);
    *xout0 = _mm_xor_si128(*xout0, xout1);
    xout1  = soft_aeskeygenassist<0x00>(*xout0);
    xout1  = _mm_shuffle_epi32(xout1, 0xAA); // see PSHUFD, set all elems to 3rd elem
    *xout2 = sl_xor(*xout2);
    *xout2 = _mm_xor_si128(*xout2, xout1);
}


template<bool SOFT_AES>
static inline void aes_genkey(const __m128i* memory, __m128i* k0, __m128i* k1, __m128i* k2, __m128i* k3, __m128i* k4, __m128i* k5, __m128i* k6, __m128i* k7, __m128i* k8, __m128i* k9)
{
    __m128i xout0 = _mm_load_si128(memory);
    __m128i xout2 = _mm_load_si128(memory + 1);
    *k0 = xout0;
    *k1 = xout2;

    SOFT_AES ? soft_aes_genkey_sub<0x01>(&xout0, &xout2) : aes_genkey_sub<0x01>(&xout0, &xout2);
    *k2 = xout0;
    *k3 = xout2;

    SOFT_AES ? soft_aes_genkey_sub<0x02>(&xout0, &xout2) : aes_genkey_sub<0x02>(&xout0, &xout2);
    *k4 = xout0;
    *k5 = xout2;

    SOFT_AES ? soft_aes_genkey_sub<0x04>(&xout0, &xout2) : aes_genkey_sub<0x04>(&xout0, &xout2);
    *k6 = xout0;
    *k7 = xout2;

    SOFT_AES ? soft_aes_genkey_sub<0x08>(&xout0, &xout2) : aes_genkey_sub<0x08>(&xout0, &xout2);
    *k8 = xout0;
    *k9 = xout2;
}


template<bool SOFT_AES>
void aes_round(__m128i key, __m128i* x0, __m128i* x1, __m128i* x2, __m128i* x3, __m128i* x4, __m128i* x5, __m128i* x6, __m128i* x7);

template<>
NOINLINE void aes_round<true>(__m128i key, __m128i* x0, __m128i* x1, __m128i* x2, __m128i* x3, __m128i* x4, __m128i* x5, __m128i* x6, __m128i* x7)
{
    *x0 = soft_aesenc(*x0, key);
    *x1 = soft_aesenc(*x1, key);
    *x2 = soft_aesenc(*x2, key);
    *x3 = soft_aesenc(*x3, key);
    *x4 = soft_aesenc(*x4, key);
    *x5 = soft_aesenc(*x5, key);
    *x6 = soft_aesenc(*x6, key);
    *x7 = soft_aesenc(*x7, key);
}

template<>
FORCEINLINE void aes_round<false>(__m128i key, __m128i* x0, __m128i* x1, __m128i* x2, __m128i* x3, __m128i* x4, __m128i* x5, __m128i* x6, __m128i* x7)
{
    *x0 = _mm_aesenc_si128(*x0, key);
    *x1 = _mm_aesenc_si128(*x1, key);
    *x2 = _mm_aesenc_si128(*x2, key);
    *x3 = _mm_aesenc_si128(*x3, key);
    *x4 = _mm_aesenc_si128(*x4, key);
    *x5 = _mm_aesenc_si128(*x5, key);
    *x6 = _mm_aesenc_si128(*x6, key);
    *x7 = _mm_aesenc_si128(*x7, key);
}


namespace xmrig {


template<Algorithm::Id ALGO, bool SOFT_AES>
static NOINLINE void cn_explode_scratchpad(cryptonight_ctx *ctx)
{
    constexpr CnAlgo<ALGO> props;
    constexpr size_t N = (props.memory() / sizeof(__m128i)) / (props.half_mem() ? 2 : 1);

    __m128i xin0, xin1, xin2, xin3, xin4, xin5, xin6, xin7;
    __m128i k0, k1, k2, k3, k4, k5, k6, k7, k8, k9;

    const __m128i* input = reinterpret_cast<const __m128i*>(ctx->state);
    __m128i* output = reinterpret_cast<__m128i*>(ctx->memory);

    aes_genkey<SOFT_AES>(input, &k0, &k1, &k2, &k3, &k4, &k5, &k6, &k7, &k8, &k9);

    const auto *start = props.half_mem() && !ctx->first_half
        ? reinterpret_cast<const __m128i*>(ctx->save_state) : input + 4;
    xin0 = _mm_load_si128(start + 0);
    xin1 = _mm_load_si128(start + 1);
    xin2 = _mm_load_si128(start + 2);
    xin3 = _mm_load_si128(start + 3);
    xin4 = _mm_load_si128(start + 4);
    xin5 = _mm_load_si128(start + 5);
    xin6 = _mm_load_si128(start + 6);
    xin7 = _mm_load_si128(start + 7);

    constexpr int output_increment = 64 / sizeof(__m128i);
    constexpr int prefetch_dist = 2048 / sizeof(__m128i);

    __m128i* e = output + N - prefetch_dist;
    __m128i* prefetch_ptr = output + prefetch_dist;

    for (int i = 0; i < 2; ++i) {
        do {
            _mm_prefetch((const char*)(prefetch_ptr), _MM_HINT_T0);
            _mm_prefetch((const char*)(prefetch_ptr + output_increment), _MM_HINT_T0);

            aes_round<SOFT_AES>(k0, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k1, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k2, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k3, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k4, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k5, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k6, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k7, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k8, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);
            aes_round<SOFT_AES>(k9, &xin0, &xin1, &xin2, &xin3, &xin4, &xin5, &xin6, &xin7);

            _mm_store_si128(output + 0, xin0);
            _mm_store_si128(output + 1, xin1);
            _mm_store_si128(output + 2, xin2);
            _mm_store_si128(output + 3, xin3);

            _mm_store_si128(output + output_increment + 0, xin4);
            _mm_store_si128(output + output_increment + 1, xin5);
            _mm_store_si128(output + output_increment + 2, xin6);
            _mm_store_si128(output + output_increment + 3, xin7);

            output += output_increment * 2;
            prefetch_ptr += output_increment * 2;
        } while (output < e);
        e += prefetch_dist;
        prefetch_ptr = output;
    }

    if (props.half_mem() && ctx->first_half) {
        __m128i* p = reinterpret_cast<__m128i*>(ctx->save_state);
        _mm_store_si128(p + 0, xin0);
        _mm_store_si128(p + 1, xin1);
        _mm_store_si128(p + 2, xin2);
        _mm_store_si128(p + 3, xin3);
        _mm_store_si128(p + 4, xin4);
        _mm_store_si128(p + 5, xin5);
        _mm_store_si128(p + 6, xin6);
        _mm_store_si128(p + 7, xin7);
    }
}


template<Algorithm::Id ALGO, bool SOFT_AES>
static NOINLINE void cn_implode_scratchpad(cryptonight_ctx *ctx)
{
    constexpr CnAlgo<ALGO> props;
    constexpr size_t N = (props.memory() / sizeof(__m128i)) / (props.half_mem() ? 2 : 1);

    __m128i xout0, xout1, xout2, xout3, xout4, xout5, xout6, xout7;
    __m128i k0, k1, k2, k3, k4, k5, k6, k7, k8, k9;

    const __m128i *input = reinterpret_cast<const __m128i*>(ctx->memory);
    __m128i *output = reinterpret_cast<__m128i*>(ctx->state);

    aes_genkey<SOFT_AES>(output + 2, &k0, &k1, &k2, &k3, &k4, &k5, &k6, &k7, &k8, &k9);

    xout0 = _mm_load_si128(output + 4);
    xout1 = _mm_load_si128(output + 5);
    xout2 = _mm_load_si128(output + 6);
    xout3 = _mm_load_si128(output + 7);
    xout4 = _mm_load_si128(output + 8);
    xout5 = _mm_load_si128(output + 9);
    xout6 = _mm_load_si128(output + 10);
    xout7 = _mm_load_si128(output + 11);

    const __m128i* input_begin = input;
    for (size_t part = 0; part < (props.half_mem() ? 2 : 1); ++part) {
        if (props.half_mem() && (part == 1)) {
            input = input_begin;
            ctx->first_half = false;
            cn_explode_scratchpad<ALGO, SOFT_AES>(ctx);
        }

        constexpr int input_increment = 64 / sizeof(__m128i);
        for (size_t i = 0; i < N;) {
            xout0 = _mm_xor_si128(_mm_load_si128(input + 0), xout0);
            xout1 = _mm_xor_si128(_mm_load_si128(input + 1), xout1);
            xout2 = _mm_xor_si128(_mm_load_si128(input + 2), xout2);
            xout3 = _mm_xor_si128(_mm_load_si128(input + 3), xout3);

            xout4 = _mm_xor_si128(_mm_load_si128(input + input_increment + 0), xout4);
            xout5 = _mm_xor_si128(_mm_load_si128(input + input_increment + 1), xout5);
            xout6 = _mm_xor_si128(_mm_load_si128(input + input_increment + 2), xout6);
            xout7 = _mm_xor_si128(_mm_load_si128(input + input_increment + 3), xout7);

            input += input_increment * 2;
            i += 8;

            if (i < N) {
                _mm_prefetch((const char*)(input), _MM_HINT_T0);
                _mm_prefetch((const char*)(input + input_increment), _MM_HINT_T0);
            }

            aes_round<SOFT_AES>(k0, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k1, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k2, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k3, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k4, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k5, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k6, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k7, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k8, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
            aes_round<SOFT_AES>(k9, &xout0, &xout1, &xout2, &xout3, &xout4, &xout5, &xout6, &xout7);
        }
    }

    _mm_store_si128(output + 4, xout0);
    _mm_store_si128(output + 5, xout1);
    _mm_store_si128(output + 6, xout2);
    _mm_store_si128(output + 7, xout3);
    _mm_store_si128(output + 8, xout4);
    _mm_store_si128(output + 9, xout5);
    _mm_store_si128(output + 10, xout6);
    _mm_store_si128(output + 11, xout7);
}


} /* namespace xmrig */


alignas(64) static const uint32_t tweak1_table[256] = { 268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,268435456,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,805306368,0,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456,805306368,268435456 };


namespace xmrig {


static inline void cryptonight_monero_tweak(uint64_t *mem_out, __m128i bx0, __m128i cx)
{
    __m128i tmp = _mm_xor_si128(bx0, cx);
    mem_out[0] = _mm_cvtsi128_si64(tmp);

    tmp = _mm_castps_si128(_mm_movehl_ps(_mm_castsi128_ps(tmp), _mm_castsi128_ps(tmp)));
    uint64_t vh = _mm_cvtsi128_si64(tmp);

    mem_out[1] = vh ^ tweak1_table[static_cast<uint32_t>(vh) >> 24];
}


// Interleave the lanes at each dependent scratchpad access. Software AES and non-SSE4.1 CPUs
// use this loop, with the same initial state and tweak as the patched assembly.
template<Algorithm::Id ALGO, size_t LANES, bool SOFT_AES>
static void cryptonight_mainloop(cryptonight_ctx **ctx)
{
    constexpr CnAlgo<ALGO> props;
    __m128i a[LANES], b[LANES], tweak[LANES];
    for (size_t lane = 0; lane < LANES; ++lane) {
        const auto *h = reinterpret_cast<const uint64_t *>(ctx[lane]->state);
        a[lane] = _mm_set_epi64x(h[1] ^ h[5], h[0] ^ h[4]);
        b[lane] = _mm_set_epi64x(h[3] ^ h[7], h[2] ^ h[6]);
        tweak[lane] = _mm_set_epi64x(ctx[lane]->tweak1_2, 0);
    }

    for (size_t i = 0; i < props.iterations(); ++i) {
        __m128i *ptr[LANES], c[LANES], previous[LANES];
        for (size_t lane = 0; lane < LANES; ++lane) {
            const size_t offset = _mm_cvtsi128_si64(a[lane]) & props.mask();
            ptr[lane] = reinterpret_cast<__m128i *>(ctx[lane]->memory + offset);
            c[lane] = _mm_load_si128(ptr[lane]);
        }
        for (size_t lane = 0; lane < LANES; ++lane) {
            c[lane] = SOFT_AES ? soft_aesenc(c[lane], a[lane]) : _mm_aesenc_si128(c[lane], a[lane]);
            cryptonight_monero_tweak(reinterpret_cast<uint64_t *>(ptr[lane]), b[lane], c[lane]);
        }
        for (size_t lane = 0; lane < LANES; ++lane) {
            const size_t offset = _mm_cvtsi128_si64(c[lane]) & props.mask();
            ptr[lane] = reinterpret_cast<__m128i *>(ctx[lane]->memory + offset);
            previous[lane] = _mm_load_si128(ptr[lane]);
        }
        for (size_t lane = 0; lane < LANES; ++lane) {
            uint64_t hi;
            const uint64_t lo = umul128(_mm_cvtsi128_si64(c[lane]), _mm_cvtsi128_si64(previous[lane]), &hi);
            a[lane] = _mm_add_epi64(a[lane], _mm_set_epi64x(lo, hi));
            _mm_store_si128(ptr[lane], _mm_xor_si128(a[lane], tweak[lane]));
            a[lane] = _mm_xor_si128(a[lane], previous[lane]);
            b[lane] = c[lane];
        }
    }
}


template<Algorithm::Id ALGO, size_t LANES, bool SOFT_AES>
static void cryptonight_hash(const uint8_t *input, size_t size, uint8_t *output, cryptonight_ctx **ctx,
                             cn_mainloop_fun mainloop)
{
    constexpr CnAlgo<ALGO> props;
    static_assert(props.base() == Algorithm::CN_1, "only CN_1-based GhostRider variants are compiled");

    if (size < 43) {
        std::memset(output, 0, 32 * LANES);
        return;
    }

    for (size_t lane = 0; lane < LANES; ++lane) {
        const uint8_t *data = input + lane * size;
        auto *c = ctx[lane];
        keccak(data, size, c->state);
        if (props.half_mem()) {
            c->first_half = true;
        }
        cn_explode_scratchpad<ALGO, SOFT_AES>(c);

        // Variant 1 reads an unaligned word at byte 35, mixed with the last Keccak word.
        uint64_t word;
        std::memcpy(&word, data + 35, sizeof(word));
        c->tweak1_2 = word ^ reinterpret_cast<const uint64_t *>(c->state)[24];
    }

    if (!SOFT_AES && mainloop) {
        ctx[0]->tweak1_table = tweak1_table;
        mainloop(ctx);
    }
    else {
        cryptonight_mainloop<ALGO, LANES, SOFT_AES>(ctx);
    }

    for (size_t lane = 0; lane < LANES; ++lane) {
        auto *c = ctx[lane];
        cn_implode_scratchpad<ALGO, SOFT_AES>(c);
        keccakf(reinterpret_cast<uint64_t *>(c->state), 24);
        extra_hashes[c->state[0] & 3](c->state, 200, output + 32 * lane);
    }
}


} /* namespace xmrig */


#endif /* XMRIG_CRYPTONIGHT_X86_H */
