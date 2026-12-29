// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include "nvidia-matrix.h"

namespace mom::nvidia {

// AdaptiveCpp lowers local atomic_ref operations through a generic pointer. Keep the
// shared address space explicit on Pascal to avoid a runtime address-space branch.
// Only for aligned uint32_t objects in work-group local memory.
class LocalAtomicU32 {
  using Portable = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space>;
  std::uint32_t& word;

public:
  explicit LocalAtomicU32(std::uint32_t& target) : word(target) {}

  std::uint32_t exchange(std::uint32_t value) const {
    __acpp_if_target_sscp(if (ptx_target_sm(60) == 61) {
      std::uint32_t old;
      asm volatile("%{ .reg .u64 p; cvta.to.shared.u64 p, %1; atom.shared.exch.b32 %0, [p], %2; %}"
                   : "=r"(old)
                   : "l"(reinterpret_cast<std::uintptr_t>(&word)), "r"(value)
                   : "memory");
      return old;
    })
    return Portable(word).exchange(value);
  }

  std::uint32_t fetch_add(std::uint32_t value) const {
    __acpp_if_target_sscp(if (ptx_target_sm(60) == 61) {
      std::uint32_t old;
      asm volatile("%{ .reg .u64 p; cvta.to.shared.u64 p, %1; atom.shared.add.u32 %0, [p], %2; %}"
                   : "=r"(old)
                   : "l"(reinterpret_cast<std::uintptr_t>(&word)), "r"(value)
                   : "memory");
      return old;
    })
    return Portable(word).fetch_add(value);
  }
};

} // namespace mom::nvidia
