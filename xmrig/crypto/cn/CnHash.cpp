/* XMRig
 * Copyright 2018      Lee Clagett <https://github.com/vtnerd>
 * Copyright 2018-2021 SChernykh   <https://github.com/SChernykh>
 * Copyright 2016-2021 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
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

#include "crypto/cn/CnHash.h"
#include "crypto/cn/CryptoNight_x86.h"
#include "crypto/common/VirtualMemory.h"

#include <cstring>


namespace xmrig {


template<Algorithm::Id ALGO, size_t LANES>
static constexpr CnHash variant()
{
    constexpr CnAlgo<ALGO> props;
    constexpr uint32_t scratchpad = props.mask() + 16;
    static_assert(LANES == 1 || LANES == 2 || LANES == 4);
    static_assert(scratchpad == props.memory() / (props.half_mem() ? 2 : 1));
    static_assert(LANES * scratchpad <= Algorithm::l3(Algorithm::GHOSTRIDER_RTM));

    return { LANES, scratchpad, props.iterations(), cryptonight_hash<ALGO, LANES, false>,
             cryptonight_hash<ALGO, LANES, true> };
}


#ifdef XMRIG_FEATURE_ASM
extern "C" void cnv1_single_mainloop_asm(cryptonight_ctx **ctx);
extern "C" void cnv1_double_mainloop_asm(cryptonight_ctx **ctx);
extern "C" void cnv1_quad_mainloop_asm(cryptonight_ctx **ctx);


static constexpr size_t slotSize = 0x800;

// Each template ends in a sentinel after its return. Bound both the scan and the copy
// to one slot, and use memcpy for potentially unaligned instruction operands.
static bool patchCode(uint8_t *dst, const CnHash &variant)
{
    cn_mainloop_fun source = cnv1_single_mainloop_asm;
    if (variant.lanes == 2) source = cnv1_double_mainloop_asm;
    if (variant.lanes == 4) source = cnv1_quad_mainloop_asm;
    auto p = reinterpret_cast<const uint8_t *>(source);

#   if defined(_MSC_VER)
    // Visual Studio may place a trampoline in debug builds.
    if (p[0] == 0xE9) {
        int32_t offset;
        std::memcpy(&offset, p + 1, sizeof(offset));
        p += 5 + static_cast<ptrdiff_t>(offset);
    }
#   endif

    // Reject a mismatched template before it can use an unpatched scratchpad offset.
    const unsigned expectedMasks = variant.lanes == 1 ? 2 : variant.lanes == 2 ? 6 : 16;
    unsigned iterations = 0, masks = 0;
    constexpr CnAlgo<Algorithm::CN_1> original;
    for (size_t i = 0; i + sizeof(uint32_t) <= slotSize; ) {
        uint32_t word;
        std::memcpy(&word, p + i, sizeof(word));
        if (word == 0xDEADC0DE) {
            std::memcpy(dst + i, &word, sizeof(word));
            return iterations == 1 && masks == expectedMasks;
        }
        if (word == original.iterations()) {
            word = variant.iterations;
            ++iterations;
        }
        else if (word == original.mask()) {
            word = variant.scratchpad - 16;
            ++masks;
        }
        else {
            dst[i] = p[i];
            ++i;
            continue;
        }
        std::memcpy(dst + i, &word, sizeof(word));
        i += sizeof(word);
    }
    return false;
}
#endif


// Consensus order for select_indices(). Publish only complete, RX-protected assembly loops.
// All variants have an intrinsic fallback if allocation or patching fails.
const std::array<CnHash, 6> cn_gr = [] {
    std::array variants = {
        variant<Algorithm::CN_GR_0, 4>(),
        variant<Algorithm::CN_GR_1, 4>(),
        variant<Algorithm::CN_GR_2, 1>(),
        variant<Algorithm::CN_GR_3, 2>(),
        variant<Algorithm::CN_GR_4, 4>(),
        variant<Algorithm::CN_GR_5, 4>()
    };

#   ifdef XMRIG_FEATURE_ASM
    const size_t size = variants.size() * slotSize;
    auto base = static_cast<uint8_t *>(VirtualMemory::allocateExecutableMemory(size, false));
    if (!base) {
        return variants;
    }

    for (size_t i = 0; i < variants.size(); ++i) {
        if (!patchCode(base + i * slotSize, variants[i])) {
            VirtualMemory::freeLargePagesMemory(base, size);
            return variants;
        }
    }
    if (!VirtualMemory::protectRX(base, size)) {
        VirtualMemory::freeLargePagesMemory(base, size);
        return variants;
    }

    VirtualMemory::flushInstructionCache(base, size);
    for (size_t i = 0; i < variants.size(); ++i) {
        variants[i].mainloop = reinterpret_cast<cn_mainloop_fun>(base + i * slotSize);
    }
#   endif
    return variants;
}();


} // namespace xmrig
