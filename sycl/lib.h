// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

// Engineering addons use the DLL ABI; the native executable binds the same functions directly.
#if defined(_WIN32) && defined(MOM_NATIVE_RUNTIME)
#define MOM_SYCL_API
#elif defined(_WIN32) && defined(MOM_SYCL_BUILD)
#define MOM_SYCL_API __declspec(dllexport)
#elif defined(_WIN32)
#define MOM_SYCL_API __declspec(dllimport)
#else
#define MOM_SYCL_API
#endif

// Discovery and compute dispatch use the same algorithm families.
enum class DEV {
  CPU,
  RX_CPU,
  CN_GPU,
  C29_GPU,
  C30_GPU,
  PROGPOW_GPU,
  ETHASH_FAMILY_GPU,
  AUTOLYKOS2_GPU,
  PEARLHASH_GPU,
  FISHHASH_GPU,
  KARLSENHASHV2_GPU,
  MISC_GPU,
  VERTHASH_GPU,
  ZCASH_EQUIHASH_GPU,
  BEAMHASH3_GPU,
};

// Append eligible GPU devices and backend hints to the controller's CPU device lists.
MOM_SYCL_API void algo_params(const std::map<std::string, DEV>& gpu_algos, std::map<std::string, std::string>& result);

// Tell the library whether a worker's first job is a test or benchmark rather than mining. A kernel that detects a
// silently degraded device state (see sycl/windows-gpu-memory.h) then fails instead of warning, so that no measurement
// reports the degraded rate as valid. Call on the loop thread before the worker's compute thread starts.
MOM_SYCL_API void sycl_set_strict_device_checks(bool strict);

// GPU entry points reuse serialized per-device state. Internal event chains may overlap independent
// stages, but caller-owned upload/readback memory must be retired before return or exception unwind.
// C29 alone can leave host cycle searches pending: they own retired graph data, are drained by
// input_size == 0 polls, and join at cleanup; they must never retain caller input/output pointers.
MOM_SYCL_API void cn_gpu(const uint8_t* inputs, unsigned input_size, uint8_t* output, unsigned batch,
                         const std::string& dev_str);

MOM_SYCL_API int c29(unsigned job_id, unsigned c29_proof_size, const uint8_t* inputs, unsigned input_size,
                     uint8_t* output, uint32_t* output_edges, uint64_t* pnonce, const std::string& dev_str);

MOM_SYCL_API int c30(unsigned job_id, unsigned proof_size, const uint8_t* input, unsigned input_size, uint8_t* output,
                     uint32_t* output_edges, uint64_t* pnonce, const std::string& dev_str);

// Single-blob PoW entry points (kawpow through verthash below) return how many distinct target
// hits they found, at most GPU_MAX_HITS (native/consts.h). Hit i is written to pnonce[i],
// output + i * HASH_LEN and, where produced, mix_hash + i * HASH_LEN. Entries that take their
// start nonce from pnonce read pnonce[0] before writing hits. Test mode reports one hit.
MOM_SYCL_API int kawpow(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                        uint8_t* mix_hash, uint64_t* pnonce, uint64_t target, unsigned intensity, bool is_test,
                        bool is_benchmark, const std::string& dev_str);

// FiroPow / EvrProgPow: ProgPoW-0.9.4 variants of KawPoW. Same gpu_progpow_hash_fun ABI; each bakes
// its own epoch/period divisors + keccak seal (FiroPow: padding-constant seal; EvrProgPow: KawPoW
// seal with the EVRMORE-PROGPOW magic).
MOM_SYCL_API int firopow(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                         uint8_t* mix_hash, uint64_t* pnonce, uint64_t target, unsigned intensity, bool is_test,
                         bool is_benchmark, const std::string& dev_str);

MOM_SYCL_API int evrprogpow(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                            uint8_t* output, uint8_t* mix_hash, uint64_t* pnonce, uint64_t target, unsigned intensity,
                            bool is_test, bool is_benchmark, const std::string& dev_str);

// MeowPow (Meowcoin): KawPoW variant with the classic-Ethereum DAG sizing but a shorter ProgPoW inner
// loop (REGS 16, CNT_CACHE 6, CNT_MATH 9), period 6, and the "MEOWCOINMEOWPOW" keccak seal magic.
MOM_SYCL_API int meowpow(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                         uint8_t* mix_hash, uint64_t* pnonce, uint64_t target, unsigned intensity, bool is_test,
                         bool is_benchmark, const std::string& dev_str);

// ProgPoW 0.9.2 (Zano ProgPowZ, Epic Cash ProgPow): 32/12/20 loop, period 50, epoch 30000, 256 dataset
// parents and a seal without magic that absorbs the header again; Zano numbers its math cases differently.
MOM_SYCL_API int progpowz(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                          uint8_t* output, uint8_t* mix_hash, uint64_t* pnonce, uint64_t target, unsigned intensity,
                          bool is_test, bool is_benchmark, const std::string& dev_str);

MOM_SYCL_API int progpow(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                         uint8_t* mix_hash, uint64_t* pnonce, uint64_t target, unsigned intensity, bool is_test,
                         bool is_benchmark, const std::string& dev_str);

MOM_SYCL_API int etchash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                         uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* seed_hash,
                         unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// Conflux Octopus: 32-byte problem hash plus an 8-byte nonce at offset 32.
// SYCL-native acceleration retains the portable SYCL fallback on unsupported devices.
// In place of an epoch seed, Core may supply the next legal batch start (8 bytes LE) for this job generation.
MOM_SYCL_API int octopus(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                         uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* next_nonce_le,
                         unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// Retire a carried sub-millisecond head slice before the worker leaves this job or device.
MOM_SYCL_API void octopus_drain(unsigned job_id, const std::string& dev_str);

// `hashes` receives the nonces evaluated: the batch, or fewer when a truncated table skips nonces it lacks rows for.
MOM_SYCL_API int autolykos2(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                            uint8_t* output, uint64_t* pnonce, const uint8_t* target, unsigned intensity, bool is_test,
                            bool is_benchmark, const std::string& dev_str, uint64_t* hashes);

// FishHash is an Ethash-derived, BLAKE3-wrapped PoW with a fixed 4.6 GB DAG. Offline vectors use a
// 40-byte header with a little-endian nonce at offset 32; live Iron Fish uses a 180-byte header with
// big-endian randomness at offset 172. The target follows the corresponding layout; seed_hash is unused.
MOM_SYCL_API int fishhash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                          uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* seed_hash,
                          unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// KarlsenHashV2 (Karlsen KLS): FishHashPlus -- the FishHash 4.6 GB DAG with a folded index derivation
// and plain-BLAKE3 wrapping. The 80-byte Kaspa blob holds the nonce at offset 72. In place of an
// epoch seed, Core may supply the next legal batch start (8 bytes LE) for this job generation.
MOM_SYCL_API int karlsenhashv2(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                               uint8_t* output, uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target,
                               const uint8_t* next_nonce_le, unsigned intensity, bool is_test, bool is_benchmark,
                               const std::string& dev_str);

// Retire an unclaimed prediction before the worker leaves this job or device.
MOM_SYCL_API void karlsenhashv2_drain(unsigned job_id, const std::string& dev_str);

// Hoosat HooHash v1.1.0: accelerated FP64 search filter with canonical host verification.
// Its 80-byte Kaspa-family header carries the little-endian nonce at offset 72.
MOM_SYCL_API int hoohash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                         uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* seed_hash,
                         unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// WagLayla WalaHash: BLAKE3/SHA3-256 HeavyHash with a per-header 64x64 nibble matrix.
// Same 80-byte header and etchash ABI as the other small-blob variants.
MOM_SYCL_API int walahash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                          uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* seed_hash,
                          unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// XelisHashV3: 531-KiB scratchpad PoW over a 112-byte header; nonce is 8-byte big-endian at 40.
// Shares the etchash ABI; mix_hash and seed_hash are unused.
MOM_SYCL_API int xelishashv3(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                             uint8_t* output, uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target,
                             const uint8_t* seed_hash, unsigned intensity, bool is_test, bool is_benchmark,
                             const std::string& dev_str);

// NexaPoW/Echelon: either a 40-byte header with an 8-byte nonce at offset 32, or a 48-byte header
// with a fixed 8-byte extranonce followed by the 8-byte big-endian miner nonce.
MOM_SYCL_API int nexapow(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                         uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* seed_hash,
                         unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// QPoW (Quantus): 72-byte blob = mining hash, the nonce's high half, little-endian search counter at offset 64
// (sycl/qpow/qpow.cpp). Each hit's 64-byte hash is split between output and mix_hash; seed_hash is unused.
MOM_SYCL_API int qpow(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                      uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* seed_hash,
                      unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// Verthash: fixed external 1.20-GiB dataset, 80-byte Bitcoin header, 4-byte nonce at offset 76.
// Shares the etchash ABI; mix_hash and seed_hash are unused and pnonce's low 32 bits carry the nonce.
MOM_SYCL_API int verthash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                          uint8_t* mix_hash, uint64_t* pnonce, const uint8_t* target, const uint8_t* seed_hash,
                          unsigned intensity, bool is_test, bool is_benchmark, const std::string& dev_str);

// ZHash / Equihash 144,5 (Bitcoin Gold): 140-byte Zcash-family header and 100-byte proof.
// Uses the Equihash out-of-band solution ABI; pnonce points inside the header nonce field.
MOM_SYCL_API int zhash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                       uint8_t* solution_out, uint64_t* pnonce, const uint8_t* target, unsigned intensity, bool is_test,
                       bool is_benchmark, const std::string& dev_str);

// Equihash 192,7 (Zclassic): 140-byte Zcash-family header and 400-byte proof.
MOM_SYCL_API int equihash192_7(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                               uint8_t* solution_out, uint64_t* pnonce, const uint8_t* target, unsigned intensity,
                               bool is_test, bool is_benchmark, const std::string& dev_str);

// Equihash 125,4 (ZelHash / Flux): Wagner bucket-collision solver (Tromp/djezo lineage). C29-like
// ABI -- the 32-byte nonce lives in the 140-byte header (offset 108); the solver returns a solution
// COUNT and writes the 52-byte compressed solution(s) out-of-band into solution_out. 256-bit big
// target. is_test runs the M1 gen-kernel validation path (dumps the first entries' expanded rows).
MOM_SYCL_API int zelhash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                         uint8_t* solution_out, uint64_t* pnonce, const uint8_t* target, unsigned intensity,
                         bool is_test, bool is_benchmark, const std::string& dev_str);

// BeamHash III (Beam): Wagner k=5 bucket-collision solver. Same c29-like ABI as zelhash. Input
// is the prework(32)||nonce(8)||extranonce(4) blob; the solver writes the 104-byte solution(s)
// out-of-band into solution_out and returns the count. is_test runs the M1 gen-validation path.
MOM_SYCL_API int beamhash3(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size,
                           uint8_t* solution_out, uint64_t* pnonce, const uint8_t* target, unsigned intensity,
                           bool is_test, bool is_benchmark, const std::string& dev_str);

// pearlhash: input is the 76-byte incomplete header; pseed is the search seed (in/out, set to the winning seed on a
// hit); intensity carries M and the explicit shape fields may select rectangular M/N/K/rank profiles. Returns the
// number of distinct winning tiles captured (test mode: 1), each a separate share whose pool-ready base64 PlainProof is
// available from pearlhash_claim(index). Only the current certificate V3 salted noise-seed chain is supported.
MOM_SYCL_API int pearlhash(unsigned job_id, uint32_t height, const uint8_t* input, unsigned input_size, uint8_t* output,
                           uint64_t* pseed, const uint8_t* target, unsigned intensity, bool is_test, bool is_benchmark,
                           const std::string& dev_str, const std::string& backend, unsigned n, unsigned k,
                           unsigned rank, unsigned cert_version, const uint8_t* base_target = nullptr);
MOM_SYCL_API const char* pearlhash_claim(unsigned index, uint8_t jackpot[32], uint32_t* adjustment_factor);
// Rank-128-equivalent GEMM MACs per PearlHash attempt: m*n*k*128/rank.  This is the
// pool accounting unit, so different valid V3 ranks remain directly comparable.
MOM_SYCL_API uint64_t pearlhash_attempt_hashes(unsigned intensity, unsigned n, unsigned k, unsigned rank);

// Publish the SYCL program build options for a worker's first job (algo, public device name). Call
// on the loop thread before the worker's compute thread starts: it may write the environment.
MOM_SYCL_API void sycl_set_compile_options(const std::string& algo, const std::string& dev_str);

enum class SyclCompileOptions { none, etchash, progpow, autolykos2, cnGpu, alchemistLargeGrf, hoohash };

// Keep the route available to Core before the call can delay-load the optional Windows SYCL DLL.
inline constexpr SyclCompileOptions sycl_compile_options_for(std::string_view algo) {
  if (algo == "etchash") return SyclCompileOptions::etchash;
  if (algo == "kawpow" || algo == "firopow" || algo == "evrprogpow" || algo == "meowpow" || algo == "progpowz" ||
      algo == "progpow")
    return SyclCompileOptions::progpow;
  if (algo == "autolykos2") return SyclCompileOptions::autolykos2;
  if (algo == "cn/gpu") return SyclCompileOptions::cnGpu;
  if (algo == "hoohash") return SyclCompileOptions::hoohash;
  if (algo == "c29" || algo == "c30" || algo == "zhash" || algo == "xelishashv3")
    return SyclCompileOptions::alchemistLargeGrf;
  return SyclCompileOptions::none;
}

// Release process-scoped SYCL state that requires ordered teardown while the Node environment and
// compiler runtime are still alive. The addon registers this as an environment cleanup hook; it is
// separate from C++ static destruction because runtime-compiled images have module destructors.
MOM_SYCL_API void sycl_cleanup() noexcept;
