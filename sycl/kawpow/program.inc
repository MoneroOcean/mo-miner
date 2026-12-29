constexpr uint32_t KAWPOW_EPOCH_LENGTH = 7500, KAWPOW_PERIOD_LENGTH = 3;
// FiroPow: consensus DAG epoch selection is in epoch.h; the ProgPoW program changes every block.
constexpr uint32_t FIROPOW_PERIOD_LENGTH = 1;
// EvrProgPow: same seal structure as KawPoW (different magic), DAG epoch every 12000 blocks.
constexpr uint32_t EVRPROGPOW_EPOCH_LENGTH = 12000, EVRPROGPOW_PERIOD_LENGTH = 3;
// MeowPow (Meowcoin): KawPoW with classic-Ethereum DAG sizing but a SHORTER ProgPoW inner loop
// (REGS 16, CNT_CACHE 6, CNT_MATH 9) and a longer period (6). Same DAG epoch (7500) as KawPoW.
constexpr uint32_t MEOWPOW_EPOCH_LENGTH = 7500, MEOWPOW_PERIOD_LENGTH = 6;
// ProgPoW 0.9.2 (Zano's ProgPowZ, Epic Cash's ProgPow): classic Ethereum epochs and sizes, 256 dataset parents.
constexpr uint32_t PROGPOW_EPOCH_LENGTH = 30000, PROGPOW_PERIOD_LENGTH = 50;
constexpr uint32_t KAWPOW_LANES = 16, KAWPOW_REGS = 32, KAWPOW_DAG_LOADS = 4, KAWPOW_CACHE_WORDS = 4096;
constexpr uint32_t KAWPOW_CNT_DAG = 64, KAWPOW_CNT_CACHE = 11, KAWPOW_CNT_MATH = 18;
// MeowPow's shorter inner loop: HALF the registers, ~half the cache/math ops.
constexpr uint32_t MEOWPOW_REGS = 16, MEOWPOW_CNT_CACHE = 6, MEOWPOW_CNT_MATH = 9;
// ProgPoW 0.9.2's longer inner loop; it sets the KawpowProgram array sizes. Every shape has REGS <= KAWPOW_REGS.
constexpr uint32_t PROGPOW_CNT_CACHE = 12, PROGPOW_CNT_MATH = 20;
constexpr uint32_t KAWPOW_DATA_LOADS = 256 / (sizeof(uint32_t) * KAWPOW_LANES), KAWPOW_DATASET_PARENTS = 512;
constexpr uint32_t PROGPOW_DATASET_PARENTS = 256;
constexpr uint32_t NODE_WORDS = 16;
constexpr uint32_t FNV_PRIME = 0x01000193U, FNV_OFFSET_BASIS = 0x811c9dc5U;
constexpr uint32_t MAX_KAWPOW_OUTPUTS = 15;

constexpr uint32_t RAVENCOIN_KAWPOW[15] = {0x00000072, 0x00000041, 0x00000056, 0x00000045, 0x0000004E,
                                           0x00000043, 0x0000004F, 0x00000049, 0x0000004E, 0x0000004B,
                                           0x00000041, 0x00000057, 0x00000050, 0x0000004F, 0x00000057};

// EvrProgPow seal magic: ASCII "EVRMORE-PROGPOW" (hyphen 0x2D at index 7). Same 15-word placement
// (st[10..24] initial / st[16..24] final) and seal structure as KawPoW -- only the data differs.
constexpr uint32_t EVRMORE_EVRPROGPOW[15] = {
    0x00000045, 0x00000056, 0x00000052, 0x0000004D, 0x0000004F, // E V R M O
    0x00000052, 0x00000045, 0x0000002D, 0x00000050, 0x00000052, // R E - P R
    0x0000004F, 0x00000047, 0x00000050, 0x0000004F, 0x00000057  // O G P O W
};

// MeowPow seal magic: ASCII "MEOWCOINMEOWPOW" (Meowcoin consensus kawpow_hash domain string). Same
// 15-word placement / seal structure as KawPoW; only the magic data differs.
constexpr uint32_t MEOWCOIN_MEOWPOW[15] = {
    0x0000004D, 0x00000045, 0x0000004F, 0x00000057, 0x00000043, // M E O W C
    0x0000004F, 0x00000049, 0x0000004E, 0x0000004D, 0x00000045, // O I N M E
    0x0000004F, 0x00000057, 0x00000050, 0x0000004F, 0x00000057  // O W P O W
};

// FiroPow uses the chfast/ethash (EIP-1057) dataset sizing, NOT the classic Ethereum sizing baked into data_sizes.h
// (which KawPoW/Ravencoin uses). The light CACHE sizing is identical between the two (so cache_sizes[epoch] +
// ethash_get_seedhash + ethash_compute_cache_nodes are reused), but the full DATASET is larger: init 1.5 GiB (vs 1
// GiB), growth 8 MiB/epoch, num_items = largest prime <= init/128 + epoch*growth/128, then *128 bytes. The DAG-gen
// kernel and search are otherwise identical -- only the node count (and thus the search modulus) changes.
// FIRO_FULL_DATASET_INIT_ITEMS and FIRO_FULL_DATASET_GROWTH_ITEMS are in epoch.h.
// EvrProgPow uses the SAME chfast/EIP-1057 prime sizing but a 3 GiB init (confirmed against the
// EvrmoreOrg/cpp-evrprogpow reference: full_dataset_init=(1<<30)*3, growth=1<<23, num_items=
// largest_prime(init/128 + epoch*growth/128)*128; epoch 0 = 25165813 items = 3.0000 GiB).
constexpr int EVR_FULL_DATASET_INIT_ITEMS = ((1u << 30) * 3) / 128; // 25165824 (3 GiB)
constexpr int EVR_FULL_DATASET_GROWTH_ITEMS = (1 << 23) / 128;      // 65536 per epoch
// MeowPoW scales the epoch used to size both dataset and cache from epoch 110 (height 825000).
// The seed still uses the real epoch. Only the growth term quadruples, giving a 4.44 GiB DAG at the
// transition and 32 MiB of growth per epoch thereafter.
constexpr int MEOW_FULL_DATASET_INIT_ITEMS = (1 << 30) / 128;   // 8388608 (1 GiB)
constexpr int MEOW_FULL_DATASET_GROWTH_ITEMS = (1 << 23) / 128; // 65536 per epoch
constexpr int MEOW_LIGHT_CACHE_INIT_ITEMS = (1 << 24) / 64;     // 262144 (16 MiB)
constexpr int MEOW_LIGHT_CACHE_GROWTH_ITEMS = (1 << 17) / 64;   // 2048 per epoch
constexpr uint32_t MEOWPOW_DAGCHANGE_EPOCH = 110;

struct KawpowCacheOp {
  uint32_t src, dst, merge_mode;
  uint32_t merge_shift;
};

struct KawpowMathOp {
  uint32_t src1, src2, dst;
  uint32_t math_selector, merge_mode, merge_shift;
};

struct KawpowDataOp {
  uint32_t dst, merge_mode, merge_shift;
};

// One period's program, including its shape. The subgroup search specializes the whole struct using
// SYCL specialization constants or AdaptiveCpp sycl::specialized so the shape loops can fold too.
// Only the active prefix of cache[] and math[] is generated (cnt_cache <= cnt_math).
struct KawpowProgram {
  KawpowCacheOp cache[PROGPOW_CNT_CACHE];
  KawpowMathOp math[PROGPOW_CNT_MATH];
  KawpowDataOp data[KAWPOW_DATA_LOADS];
  uint32_t regs, cnt_cache, cnt_math;
};

// The subgroup bundle and local-memory kernel use the same specialization constants.
#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
constexpr sycl::specialization_id<KawpowProgram> kawpow_program_id;
constexpr sycl::specialization_id<FastModData> kawpow_dag_mod_id;
#endif

struct KawpowResult {
  uint32_t count;
  uint64_t nonce[MAX_KAWPOW_OUTPUTS];
  uint32_t output[MAX_KAWPOW_OUTPUTS][8], mix_hash[MAX_KAWPOW_OUTPUTS][8];
};

// alignas(16): the per-loop dag read (device.inc) is the hottest global op (64/nonce); 16-byte
// alignment lets it lower to one 128-bit vector load (ld.global.v4.u32 / block_load) instead of 4
// scalar loads. The DAG base is 256B-aligned USM and offsets step whole DagLoads, so it is already
// 16B-aligned at runtime.
struct alignas(16) DagLoad {
  uint32_t s[KAWPOW_DAG_LOADS];
};

struct Kiss99 {
  uint32_t z, w, jsr;
  uint32_t jcong;
};

#include "device.inc"

// Per-algo ProgPoW variant: epoch/period divisors (host-side DAG/program selection) plus the keccak
// seal mode + magic words captured by the kernel. KawPoW, EvrProgPow and MeowPow share SealMode::KAWPOW
// (magic differs); FiroPow uses SealMode::FIRO and ProgPoW 0.9.2 SealMode::PROGPOW (no magic, all-zero
// tables). SealMode is defined in device.inc.
struct KawpowVariant {
  uint32_t epoch_length, period_length;
  SealMode seal;
  const uint32_t* magic; // 15 words; read only for SealMode::KAWPOW
  // Dataset sizing: chfast_init_items == 0 means classic Ethereum sizing (data_sizes.h table, KawPoW);
  // otherwise chfast/EIP-1057 sizing largest_prime(init + epoch*growth)*128 -- FiroPow 1.5 GiB init,
  // EvrProgPow 3 GiB init. Light cache sizing is identical across all three variants.
  int chfast_init_items, chfast_growth_items;
  // Light-cache chfast sizing (init/growth in 64-byte items). 0 == use the classic cache_sizes[] table
  // (KawPoW/FiroPow/EvrProgPow). MeowPow sets these because its epoch-110 dag-change scales the cache.
  int chfast_cache_init_items, chfast_cache_growth_items;
  // MeowPow "dag change" hard fork (Meowcoin core): for epoch >= this threshold, the DATASET AND CACHE
  // SIZES are computed with a scaled epoch (epoch*4) while the keccak SEED keeps the real epoch. 0
  // disables it (KawPoW/FiroPow/EvrProgPow). MeowPow uses MEOWPOW_DAGCHANGE_EPOCH (110, block 825000).
  uint32_t dagchange_epoch;
  // Inner-loop ProgPoW shape: KawPoW/FiroPow/EvrProgPow 32/11/18, MeowPow 16/6/9, ProgPoW 0.9.2 32/12/20.
  uint32_t regs, cnt_cache, cnt_math;
  uint32_t dataset_parents;
  // Zano numbers its random-math cases from add = 2 (case 0 is clz, 1 popcount); the standard order is
  // (selector % 11 + math_offset) % 11 with offset 9.
  uint32_t math_offset;
};

constexpr uint32_t PROGPOW_NO_MAGIC[15] = {};

constexpr KawpowVariant KAWPOW_VARIANT{
    KAWPOW_EPOCH_LENGTH, KAWPOW_PERIOD_LENGTH, SealMode::KAWPOW,      RAVENCOIN_KAWPOW, 0, 0, 0, 0, 0,
    KAWPOW_REGS,         KAWPOW_CNT_CACHE,     KAWPOW_CNT_MATH,       KAWPOW_DATASET_PARENTS, 0};
constexpr KawpowVariant FIROPOW_VARIANT{
    FIROPOW_EPOCH_LENGTH, FIROPOW_PERIOD_LENGTH, SealMode::FIRO, RAVENCOIN_KAWPOW, FIRO_FULL_DATASET_INIT_ITEMS,
    FIRO_FULL_DATASET_GROWTH_ITEMS, 0, 0, 0, KAWPOW_REGS, KAWPOW_CNT_CACHE, KAWPOW_CNT_MATH, KAWPOW_DATASET_PARENTS, 0};
constexpr KawpowVariant EVRPROGPOW_VARIANT{
    EVRPROGPOW_EPOCH_LENGTH, EVRPROGPOW_PERIOD_LENGTH, SealMode::KAWPOW, EVRMORE_EVRPROGPOW, EVR_FULL_DATASET_INIT_ITEMS,
    EVR_FULL_DATASET_GROWTH_ITEMS, 0, 0, 0, KAWPOW_REGS, KAWPOW_CNT_CACHE, KAWPOW_CNT_MATH, KAWPOW_DATASET_PARENTS, 0};
constexpr KawpowVariant MEOWPOW_VARIANT{MEOWPOW_EPOCH_LENGTH,
                                        MEOWPOW_PERIOD_LENGTH,
                                        SealMode::KAWPOW,
                                        MEOWCOIN_MEOWPOW,
                                        MEOW_FULL_DATASET_INIT_ITEMS,
                                        MEOW_FULL_DATASET_GROWTH_ITEMS,
                                        MEOW_LIGHT_CACHE_INIT_ITEMS,
                                        MEOW_LIGHT_CACHE_GROWTH_ITEMS,
                                        MEOWPOW_DAGCHANGE_EPOCH,
                                        MEOWPOW_REGS,
                                        MEOWPOW_CNT_CACHE,
                                        MEOWPOW_CNT_MATH,
                                        KAWPOW_DATASET_PARENTS,
                                        0};
// Zano and Epic Cash differ only in the math numbering.
constexpr KawpowVariant PROGPOWZ_VARIANT{
    PROGPOW_EPOCH_LENGTH, PROGPOW_PERIOD_LENGTH, SealMode::PROGPOW, PROGPOW_NO_MAGIC, 0, 0, 0, 0, 0,
    KAWPOW_REGS,          PROGPOW_CNT_CACHE,     PROGPOW_CNT_MATH,  PROGPOW_DATASET_PARENTS, 9};
constexpr KawpowVariant PROGPOW_VARIANT{
    PROGPOW_EPOCH_LENGTH, PROGPOW_PERIOD_LENGTH, SealMode::PROGPOW, PROGPOW_NO_MAGIC, 0, 0, 0, 0, 0,
    KAWPOW_REGS,          PROGPOW_CNT_CACHE,     PROGPOW_CNT_MATH,  PROGPOW_DATASET_PARENTS, 0};

// The shape sizes the dst/src permutation, the kiss99 draw count, and the math src index modulus
// (REGS*(REGS-1): %992 for 32 registers, %240 for MeowPoW's 16).
KawpowProgram make_program(const uint64_t period, const KawpowVariant& variant) {
  const uint32_t regs = variant.regs, cnt_cache = variant.cnt_cache, cnt_math = variant.cnt_math;
  KawpowProgram program{};
  program.regs = regs;
  program.cnt_cache = cnt_cache;
  program.cnt_math = cnt_math;
  uint32_t dst_seq[KAWPOW_REGS], src_seq[KAWPOW_REGS];

  for (uint32_t i = 0; i < regs; ++i) {
    dst_seq[i] = i;
    src_seq[i] = i;
  }

  uint32_t fnv_hash = FNV_OFFSET_BASIS;
  Kiss99 rnd{fnv1a(fnv_hash, static_cast<uint32_t>(period)), fnv1a(fnv_hash, static_cast<uint32_t>(period >> 32)),
             fnv1a(fnv_hash, static_cast<uint32_t>(period)), fnv1a(fnv_hash, static_cast<uint32_t>(period >> 32))};

  for (uint32_t i = regs; i > 1; --i) {
    std::swap(dst_seq[i - 1], dst_seq[kiss99(rnd) % i]);
    std::swap(src_seq[i - 1], src_seq[kiss99(rnd) % i]);
  }

  uint32_t dst_counter = 0, src_counter = 0, cache_counter = 0;
  uint32_t math_counter = 0;

  for (uint32_t i = 0; i < cnt_cache || i < cnt_math; ++i) {
    if (i < cnt_cache) {
      // Order matters: the src/dst sequence reads must precede the kiss99() selector draw to match
      // the reference ProgPoW program (the test vector guards this).
      const uint32_t src = src_seq[(src_counter++) % regs];
      const uint32_t dst = dst_seq[(dst_counter++) % regs];
      const uint32_t selector = kiss99(rnd);
      program.cache[cache_counter++] = {src, dst, selector % 4, merge_shift(selector)};
    }

    if (i < cnt_math) {
      const uint32_t src_rnd = kiss99(rnd) % (regs * (regs - 1));
      const uint32_t src1 = src_rnd % regs;
      uint32_t src2 = src_rnd / regs;
      if (src2 >= src1) ++src2;

      const uint32_t math_selector = kiss99(rnd);
      const uint32_t merge_selector = kiss99(rnd);
      program.math[math_counter++] = {src1,
                                      src2,
                                      dst_seq[(dst_counter++) % regs],
                                      (math_selector % 11 + variant.math_offset) % 11,
                                      merge_selector % 4,
                                      merge_shift(merge_selector)};
    }
  }

  for (uint32_t i = 0; i < KAWPOW_DATA_LOADS; ++i) {
    // The first data load always targets register 0; the rest pull from the shuffled dst sequence.
    const uint32_t dst = i == 0 ? 0 : dst_seq[(dst_counter++) % regs];
    const uint32_t selector = kiss99(rnd);
    program.data[i] = {dst, selector % 4, merge_shift(selector)};
  }

  return program;
}

// Keep the period cache specific to the variant, including the seal even when two variants generate the same
// program. Program and DAG modulus are specialization constants. The kernel captures the seal at launch.
// All members are 32-bit words, so the struct has no padding and compares bytewise.
struct KawpowBundleKey {
  KawpowProgram program;
  FastModData dag_mod;
  SealMode seal;
  uint32_t magic[15];
  bool operator==(const KawpowBundleKey& other) const { return std::memcmp(this, &other, sizeof(*this)) == 0; }
};
static_assert(sizeof(KawpowBundleKey) == sizeof(uint32_t) * (sizeof(KawpowProgram) / 4 + 4 + 1 + 15));

KawpowBundleKey make_bundle_key(const uint64_t period, const KawpowVariant& variant, const FastModData dag_mod) {
  KawpowBundleKey key{make_program(period, variant), dag_mod, variant.seal, {}};
  std::copy_n(variant.magic, 15, key.magic);
  return key;
}
