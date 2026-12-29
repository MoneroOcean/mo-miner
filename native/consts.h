// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#pragma once

constexpr unsigned HASH_LEN = 32; // length of a PoW hash / target in bytes
// A device function throws a std::string with this prefix for a job it cannot mine because of a pool field (an unknown
// seed, for example). Core reports it as a refused job, which fails that pool, and not as a device failure, which
// would replace a healthy worker process.
inline constexpr char JOB_REFUSED[] = "Job refused: ";
// Target hits one single-blob GPU dispatch can report (xmrig's 15-slot convention). Kernels drop
// hits beyond this; reaching it needs a pool target that expects >= 15 shares per batch.
constexpr unsigned GPU_MAX_HITS = 15;

// Out-of-band GPU proof/test buffers. The validation path returns 256 expanded Equihash rows.
constexpr unsigned EQUIHASH_TEST_ROWS = 256;
constexpr unsigned EQUIHASH_ROW_LEN = 20; // (K+1)*COLLISION_BYTE_LENGTH expanded collision fields
constexpr unsigned SMALL_BLOB_SOL_LEN = EQUIHASH_TEST_ROWS * EQUIHASH_ROW_LEN; // Equihash test-row dump
constexpr unsigned EQUIHASH_SOL_BUFFER_LEN = 1 + 64 * 400;                     // count + worst planned 192,7 proofs
