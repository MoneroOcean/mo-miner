// The same entry drives discovery, scratchpad sizing and RandomX configuration. GhostRider
// is the only CPU family without a RandomX configuration.
struct CpuAlgo {
  xmrig::Algorithm::Id id;
  const RandomX_ConfigurationBase* config;
};
static const std::map<std::string, CpuAlgo> cpu_algos = {
    {"ghostrider", {xmrig::Algorithm::GHOSTRIDER_RTM, nullptr}},
    {"panthera", {xmrig::Algorithm::RX_XLA, &RandomX_ScalaConfig}},
    {"rx/0", {xmrig::Algorithm::RX_0, &RandomX_MoneroConfig}},
    {"rx/2", {xmrig::Algorithm::RX_V2, &RandomX_MoneroConfigV2}},
    {"rx/wow", {xmrig::Algorithm::RX_WOW, &RandomX_WowneroConfig}},
};

// GPU algorithms with their dispatch kind and native entry point; exactly one FN slot is set.
struct GpuAlgo {
  DEV dev;
  FN fn;
};
static const std::map<std::string, GpuAlgo> gpu_algos = {
    {"cn/gpu", {DEV::CN_GPU, {.gpu_cn = cn_gpu}}},
    {"c29", {DEV::C29_GPU, {.gpu_cuckaroo = c29}}},
    {"c30", {DEV::C30_GPU, {.gpu_cuckaroo = c30}}},
    {"kawpow", {DEV::PROGPOW_GPU, {.gpu_progpow = kawpow}}},
    {"firopow", {DEV::PROGPOW_GPU, {.gpu_progpow = firopow}}},
    {"evrprogpow", {DEV::PROGPOW_GPU, {.gpu_progpow = evrprogpow}}},
    {"meowpow", {DEV::PROGPOW_GPU, {.gpu_progpow = meowpow}}},
    {"progpowz", {DEV::PROGPOW_GPU, {.gpu_progpow = progpowz}}},
    {"progpow", {DEV::PROGPOW_GPU, {.gpu_progpow = progpow}}},
    {"etchash", {DEV::ETHASH_FAMILY_GPU, {.gpu_hash = etchash}}},
    {"octopus", {DEV::ETHASH_FAMILY_GPU, {.gpu_hash = octopus}}},
    {"autolykos2", {DEV::AUTOLYKOS2_GPU, {.gpu_autolykos2 = autolykos2}}},
    {"pearlhash", {DEV::PEARLHASH_GPU, {.gpu_pearlhash = pearlhash}}},
    {"fishhash", {DEV::FISHHASH_GPU, {.gpu_hash = fishhash}}},
    {"karlsenhashv2", {DEV::KARLSENHASHV2_GPU, {.gpu_hash = karlsenhashv2}}},
    {"hoohash", {DEV::MISC_GPU, {.gpu_hash = hoohash}}},
    {"walahash", {DEV::MISC_GPU, {.gpu_hash = walahash}}},
    {"xelishashv3", {DEV::MISC_GPU, {.gpu_hash = xelishashv3}}},
    {"nexapow", {DEV::MISC_GPU, {.gpu_hash = nexapow}}},
    {"qpow", {DEV::MISC_GPU, {.gpu_hash = qpow}}},
    {"verthash", {DEV::VERTHASH_GPU, {.gpu_hash = verthash}}},
    {"equihash192_7", {DEV::ZCASH_EQUIHASH_GPU, {.gpu_equihash = equihash192_7, .solution_size = 400}}},
    {"zelhash", {DEV::ZCASH_EQUIHASH_GPU, {.gpu_equihash = zelhash, .solution_size = 52}}},
    {"zhash", {DEV::ZCASH_EQUIHASH_GPU, {.gpu_equihash = zhash, .solution_size = 100}}},
    {"beamhash3", {DEV::BEAMHASH3_GPU, {.gpu_equihash = beamhash3, .solution_size = 104}}},
};

static xmrig::VirtualMemory* alloc_huge_mem(const unsigned size) {
  xmrig::VirtualMemory* const mem = new xmrig::VirtualMemory(size, true, false, false);
  if (mem->raw()) return mem;
  delete mem;
  throw std::string("Can't allocate " + std::to_string(size) + " bytes of memory");
}

static unsigned allocation_size(const unsigned count, const unsigned item_size) {
  if (count && item_size > std::numeric_limits<unsigned>::max() / count)
    throw std::string("Requested allocation is too large");
  return count * item_size;
}

static void* alloc_mem(const unsigned size) {
  void* const mem = _mm_malloc(size, 4096);
  if (mem) return mem;
  throw std::string("Can't allocate " + std::to_string(size) + " bytes of memory");
}
