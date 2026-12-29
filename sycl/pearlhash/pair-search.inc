// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

static bool sycl_pair_enabled(const sycl::device& device, unsigned m, unsigned n, unsigned k, unsigned rank) {
  if (sizeof(size_t) < 8 || k != 16384 || !mom_is_cuda(device)) return false;
  try {
    const PowDeviceProfile capacity{device.get_info<sycl::info::device::max_compute_units>(),
                                    device.get_info<sycl::info::device::global_mem_size>(),
                                    device.get_info<sycl::info::device::max_mem_alloc_size>()};
    const auto shape = pearlhash_sycl_pair_profile(mom::nvidia::compute_capability(device), capacity);
    return shape.m && m == shape.m && n == shape.n && k == shape.k && rank == shape.rank;
  } catch (const sycl::exception&) {
    return false;
  }
}

// Each warp finishes its 64x64 rectangle and 16 proofs without a global transcript.
template <int k>
static void search_sycl_pair(sycl::queue& q, const Buffers& buffers, uint32_t seed, int m, int n, bool debug) {
  if (!buffers.Ap || !buffers.Bp ||
      ((reinterpret_cast<uintptr_t>(buffers.Ap) | reinterpret_cast<uintptr_t>(buffers.Bp)) & 15u))
    throw std::string("Unaligned PearlHash packed operand");
  static_assert(k == 8192 || k == 16384);
  constexpr int packets = k / 32;
  const uint32_t height = m / 128, width = n / 256;
  // The last group dimension varies fastest. Odd widths use single-column strips.
  const uint32_t strip = width % 2 == 0 ? 2 : 1;
  const Buffers B = buffers;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> transcript(sycl::range<1>(16 * 256), h);
    h.parallel_for(sycl::nd_range<3>({width / strip, height, strip * 256}, {1, 1, 256}),
                   [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t local = it.get_local_id(2), lane = local & 31, warp = local >> 5;
      const uint32_t row = it.get_group(1) * 128 + (warp >> 2) * 64;
      const uint32_t col = (it.get_group(0) * strip + it.get_group(2)) * 256 + (warp & 3) * 64;
      const int8_t* const a = B.Ap + static_cast<size_t>(row) * k + lane * 16;
      const int8_t* const b = B.Bp + static_cast<size_t>(col) * k + lane * 16;
      struct Packet {
        uint32_t a[4][4], b[4][4];
      };
      const auto load_words = [](uint32_t* words, const int8_t* src) __attribute__((always_inline)) {
#if defined(__NVPTX__)
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3])
                     : "l"(src));
#else
        (void)words;
        (void)src;
#endif
      };
      const auto load = [&](Packet& data, int p) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int offset = p * 2048 + i * 512;
          load_words(data.a[i], a + offset);
          load_words(data.b[i], b + offset);
        }
      };
      int32_t acc[8][4][4]{};
      const auto multiply = [&](const Packet& data) __attribute__((always_inline)) {
        // Positive inputs are in [0,127], so the existing signed int8 MMA is exact.
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) mma_m16n8k32_s8(acc[j][i], data.a[i], data.b[j / 2] + 2 * (j % 2));
      };
      Packet first, second;
      load(first, 0);
      load(second, 1);
#pragma unroll
      for (int i = 0; i < 16; ++i) transcript[i * 256 + local] = 0;
#pragma unroll 1
      for (int p = 0; p < packets; p += 4) {
        Packet third, fourth;
        load(third, p + 2);
        multiply(first);
        load(fourth, p + 3);
        multiply(second);
        // Keep the last unused lookahead inside this slab.
        load(first, (p + 4) % packets);
        multiply(third);
        load(second, (p + 5) % packets);
        multiply(fourth);
        uint32_t x = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int l = 0; l < 4; ++l) x ^= static_cast<uint32_t>(acc[j][i][l]);
        // A work-item is the sole reader and writer of its column.
        const int slot = ((p / 4) % 16) * 256 + local;
        transcript[slot] = rotl(transcript[slot], 13) ^ x;
      }
      // Lane ^4 supplies the other row of each adjacent pair. Rotation distributes
      // over XOR, so both depths need only 16 final shuffles.
      uint32_t words[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint32_t x = transcript[i * 256 + local];
        words[i] = x ^ sycl::permute_group_by_xor(it.get_sub_group(), x, 4u);
      }
      if (!(lane & 4))
        record_tile_sycl(B.result, row + 2 * (lane >> 3), col + 2 * (lane & 3), words, B.cA, B.target, debug, seed,
                         /*unroll_rounds=*/true);
    });
  });
}
