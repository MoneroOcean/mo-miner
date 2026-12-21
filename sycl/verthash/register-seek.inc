// Verthash register-seek search for the Linux AdaptiveCpp CUDA worker, where mom::nvidia::verthash_register_seek
// selects it. Included inside namespace mom_verthash.
//
// The stock search kernel computes a hash's eight seek Keccak states itself and keeps their 128 words in work-group
// memory: 89-95 registers for the Keccak and 8 KiB per 64-item group, so an SM 6.1 or 7.5 card keeps 160 or 128
// dependent dataset chains in flight where its memory serves more. Here two kernels write every nonce's seed hash and
// seek words to device memory, and the walk, which is then the dependent dataset rounds alone, keeps them in
// registers: each lane loads its own 32 words once and hands them to its team with a shuffle. The walk has no
// work-group memory, stack frame or Keccak (55-61 registers, 16 groups per SM), and computes the stock hash bit for
// bit: the same seek word reaches the same step with the same rotation.

// Four consecutive seek words. A hash owns 32 of these: lane L's two Keccak passes fill quads [8L, 8L + 8), the
// order of the stock work-group array.
struct alignas(16) SeekQuad {
  uint32_t word[4];
};
static_assert(sizeof(SeekQuad) == 16);

// The stock kernel's Keccak keeps its state on the thread stack and its round in rolled loops over tables. Inside the
// walk that is free: the walk waits for the dataset. In a kernel of its own the dataset waits for it, so these kernels
// get their own instance of the permutation with the round's loops unrolled and the state in registers.
namespace seek_keccak {
inline uint64_t rotateKeccakLane(const uint64_t value, const unsigned shift) {
  return (value << shift) | (value >> (64 - shift));
}
#define MOM_KECCAK_UNROLL _Pragma("unroll")
#include "../keccak-f1600.inc"
} // namespace seek_keccak

// The seed hash of one nonce, as the stock seed kernel computes it.
inline void seed_item(const size_t hash, const uint32_t start_nonce, const uint32_t* const header,
                      Uint2* const hashes) {
  const uint32_t nonce = start_nonce + static_cast<uint32_t>(hash);
  uint64_t st[25]{};
  for (unsigned i = 0; i < 9; ++i)
    st[i] = static_cast<uint64_t>(header[i * 2]) | (static_cast<uint64_t>(header[i * 2 + 1]) << 32);
  st[9] = static_cast<uint64_t>(header[18]) | (static_cast<uint64_t>(nonce) << 32);
  st[10] ^= 0x06u;
  st[16] ^= 0x8000000000000000ULL;
  seek_keccak::keccakF1600(st);
  for (unsigned i = 0; i < 4; ++i)
    hashes[hash * 4 + i] = {static_cast<uint32_t>(st[i]), static_cast<uint32_t>(st[i] >> 32)};
}

// One Keccak state of one hash: work item k = lane * 2 + pass writes words [16k, 16k + 16).
inline void seek_item(const size_t id, const uint32_t start_nonce, const uint32_t* const header,
                      const uint64_t* const states, SeekQuad* const seeks) {
  const size_t hash = id >> 3;
  const unsigned k = static_cast<unsigned>(id) & 7u;
  const uint32_t nonce = start_nonce + static_cast<uint32_t>(hash);
  uint64_t st[25];
  const uint64_t* const base = states + k * 25;
  for (unsigned i = 0; i < 25; ++i) st[i] = base[i];
  st[0] ^= static_cast<uint64_t>(header[18]) | (static_cast<uint64_t>(nonce) << 32);
  st[1] ^= 0x06u;
  st[8] ^= 0x8000000000000000ULL;
  seek_keccak::keccakF1600(st);
  SeekQuad* const out = seeks + hash * 32 + k * 4;
  for (unsigned i = 0; i < 4; ++i)
    out[i] = {{static_cast<uint32_t>(st[i * 2]), static_cast<uint32_t>(st[i * 2] >> 32),
               static_cast<uint32_t>(st[i * 2 + 1]), static_cast<uint32_t>(st[i * 2 + 1] >> 32)}};
}

// Call f(0) ... f(N - 1) with constant indices, so that an array indexed by them stays in registers whatever the
// compiler decides about a loop.
template <typename F, size_t... K> inline void seek_each(F&& f, std::index_sequence<K...>) { (f(K), ...); }

// Run `count` steps, each on the front word of four rotating registers. The loop must stay rolled: in an unrolled run
// the SM 7.x assembler defers every step's value update to the end of the run and keeps the items until then, two
// registers per step, and registers are resident warps here.
template <typename Step> inline void seek_run(const SeekQuad& quad, const unsigned count, Step&& step) {
  uint32_t a = quad.word[0], b = quad.word[1], c = quad.word[2], d = quad.word[3];
#pragma clang loop unroll(disable)
  for (unsigned j = 0; j < count; ++j) {
    step(a, j);
    const uint32_t front = a;
    a = b, b = c, c = d, d = front;
  }
}

// Word `word` of lane `src` (0-3) of the calling lane's team. On reflected NVIDIA PTX one segmented shuffle (clamp
// 0x1c03: four-lane segments) takes the team lane as an immediate, so the walk holds no team base or source indices.
inline uint32_t team_select(const sycl::sub_group& subgroup, const uint32_t word, const unsigned src) {
#if defined(__acpp_if_target_sscp)
  __acpp_if_target_sscp(if (mom::nvidia::ptx_target_sm(60) != 0) {
    uint32_t out;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1c03, 0xffffffff;" : "=r"(out) : "r"(word), "r"(src));
    return out;
  })
#endif
  return sycl::select_from_group(subgroup, word, (subgroup.get_local_linear_id() & ~3u) + src);
}

// The 4096 dependent rounds of one lane of one hash; four cooperating lanes per hash, as in the stock kernel.
template <uint32_t Mdiv, bool Lines>
inline void search_item(const sycl::nd_item<1>& it, const uint32_t start_nonce, const Uint2* const data,
                        const Uint2* const hashes, const SeekQuad* const seeks, const uint32_t* const target,
                        PowHits<uint32_t>* const result, const bool is_test) {
  const size_t gid = it.get_global_id(0);
  const unsigned lane = static_cast<unsigned>(gid) & 3u;
  const sycl::sub_group subgroup = it.get_sub_group();
  const size_t hash = gid >> 2;
  const uint32_t nonce = start_nonce + static_cast<uint32_t>(hash);

  Uint2 value = hashes[hash * 4 + lane];
  uint32_t accumulator = 0x811c9dc5u;
  const auto step = [&](const uint32_t word, const unsigned shift) {
    const uint32_t seek = shift ? mom_rotate(word, shift) : word;
    const uint32_t at = fnv1a(seek, accumulator) % Mdiv;
    // Lines: the dataset is in the line layout, where item `at` starts at unit at + at / 3.
    Uint2 item;
    if constexpr (Lines) item = load_item(&data[((static_cast<size_t>(at) + at / 3u) << 1) + lane]);
    else item = load_item(&data[(at << 1) + lane]);
    value.x = fnv1a(value.x, item.x);
    value.y = fnv1a(value.y, item.y);
    for (unsigned l = 0; l < 4; ++l) {
      accumulator = fnv1a(accumulator, team_select(subgroup, item.x, l));
      accumulator = fnv1a(accumulator, team_select(subgroup, item.y, l));
    }
  };

  // Lane L holds words [32L, 32L + 32) of its hash, so the 128 steps of a rotation take 32 words from each lane.
  const SeekQuad* const mine = seeks + hash * 32 + lane * 8;
  SeekQuad own[8];
  seek_each([&](const size_t quad) { own[quad] = mine[quad]; }, std::make_index_sequence<8>{});
  for (unsigned shift = 0; shift < 32; ++shift)
    for (unsigned owner = 0; owner < 4; ++owner) {
      seek_each(
          [&](const size_t quad) {
            seek_run(own[quad], 4, [&](const uint32_t word, unsigned) {
              step(team_select(subgroup, word, owner), shift);
            });
          },
          std::make_index_sequence<8>{});
    }

  uint32_t words[8];
  for (unsigned l = 0; l < 4; ++l) {
    words[l * 2] = team_select(subgroup, value.x, l);
    words[l * 2 + 1] = team_select(subgroup, value.y, l);
  }
  if (lane != 3) return;
  bool hit = true;
  for (int i = 7; i >= 0; --i)
    if (words[i] != target[i]) {
      hit = words[i] < target[i];
      break;
    }
  if ((is_test && hash == 0) || hit) mom_store_pow_hit(result, nonce, words);
}
