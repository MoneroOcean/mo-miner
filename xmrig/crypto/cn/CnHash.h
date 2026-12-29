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

#ifndef XMRIG_CN_HASH_H
#define XMRIG_CN_HASH_H


#include <array>
#include <cstddef>
#include <cstdint>


struct cryptonight_ctx;


namespace xmrig {


using cn_mainloop_fun = void (*)(cryptonight_ctx **);
using cn_hash_fun = void (*)(const uint8_t *, size_t, uint8_t *, cryptonight_ctx **, cn_mainloop_fun);


// GhostRider assigns each variant one lane width, for both hardware and software AES.
struct CnHash {
    size_t lanes;
    uint32_t scratchpad;
    uint32_t iterations;
    cn_hash_fun hardware;
    cn_hash_fun software;
    cn_mainloop_fun mainloop = nullptr;
};

extern const std::array<CnHash, 6> cn_gr;


} /* namespace xmrig */


#endif /* XMRIG_CN_HASH_H */
