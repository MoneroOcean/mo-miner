"use strict";

const dev = "gpu1*[intensity=1]";
const sequentialHeader = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

// Keep the two gold digests in wire order. Only bounded vectors have a separate compact CPU result.
/** @param {string} algo @param {number} height @param {string} label
 * @param {string} blob_hex @param {string} expected @param {string} [syclCpuExpected] */
function vector(algo, height, label, blob_hex, expected, syclCpuExpected, portableOnly = false) {
  return {
    name: `${algo} ${dev} ${label || "height " + height}`,
    gpu: true,
    ...(syclCpuExpected ? { syclCpu: true, syclCpuExpected } : {}),
    ...(portableOnly ? { portableOnly } : {}),
    timeoutMs: 15 * 60 * 1000,
    job: { algo, dev, height, noncebytes: 8, nonceoffset: 32, blob_hex },
    expected,
  };
}

module.exports = [
  // Keep the bounded CPU fixture for standards-only SYCL coverage. Windows CUDA can spend minutes in this synthetic
  // initialization path; the following recorded mainnet share is the representative GPU correctness test.
  vector("kawpow", 0, "",
    sequentialHeader + "0100000000000000",
    "fd91ea3ed018d9d823fa219f7d6bce93ba920f318f8e9b934ebb19290aa112c8 " +
      "60abafe4148f34284b2c9e2e4a222ddcba272cb0669a8673cc1d5934ba5ecbfc",
    "9a56e073b5f2bd60721df42a8074a1dd99fa4240da4552db3a5b03cc63ab93e5 " +
      "15fba995c63a7fa3d8aee12849b910ba795de3684fd423bbc975b07280579595",
    true),
  // REAL pool-ACCEPTED share captured live from RavenMiner (stratum.ravenminer.com TLS), 2026-06-18,
  // height 4415577 = epoch 588 (mainnet-scale ~5.4 GiB DAG). The pool ACCEPTED this share (network
  // consensus-validated) AND it reproduces offline -> end-to-end real-mainnet vector. blob = 32-byte
  // header + 8-byte winning nonce LITTLE-ENDIAN (nonce 0xef00000002249aaf; ef000000 = pool extranonce).
  vector("kawpow", 4415577, "recorded-share h4415577",
    "c3d504e2946989b90767a7a98b59e0770483d256a0178497b0278908ef0edac6af9a2402000000ef",
    "0000004eac670a2c1362781f7a9eaa299df135b7bbe4dd276a8eba9587733255 " +
      "2ed045ae6a3828170e292b9a105cb79586d6a74090c772ea3eb438154ae485be"),
  // FiroPow (ProgPoW-0.9.4 variant of KawPoW): EPOCH_LENGTH=1300, PERIOD_LENGTH=1, and a padding-
  // constant keccak seal (no magic array). Vectors are firoorg/firo's own firopow_test_vectors.hpp.
  // dev gpu1*[intensity=1] runs a single hash at gid 0; blob_hex = 32-byte header + 8-byte nonce LITTLE-ENDIAN
  // (the firo vector lists nonce big-endian: 85f22c9b3cd2f123 -> stored 23f1d23c9b2cf285).
  // expected = "<final_hash> <mix_hash>". Height 1 selects epoch 0; CPU coverage uses a compact DAG.
  vector("firopow", 1, "",
    "2d794e900dcad779e658de9078d9a88eee87d75f7b09a8fdd270d3a8e76650c723f1d23c9b2cf285",
    "00017c7de1fa499314f9e3dd3537546982073624f7d478592cf28a6d13929f2d " +
      "cfab3766331d6c4e6913e6688a71e4c26b7f36c1581cdbec0f5b19db8956eb50",
    "9dc31ee7b1fdf86c95143e4214f3b2ee68c550b02a9962ad51542db409f408cf " +
      "984aa8ab93d7b280e6e37c8934e934bdd9e65e088f764495ac92f1529bb7599a"),
  // REAL share captured live from WoolyPooly FIRO (pool.woolypooly.com:3104 TLS), 2026-06-18, at
  // mainnet height 1326124 = protocol epoch 1020; post-fork consensus uses terminal epoch 650
  // (~7.06 GB DAG). The pool's vardiff (4.29 GH) outruns a single
  // GPU so it was submitted stale, but the hash is a genuine mainnet-job result and reproduces offline
  // (correctness anchored by firo's own height 1/2/1300 reference vectors above). blob = 32-byte header
  // + 8-byte winning nonce LE (nonce 0x2e6f000020c42945).
  // Recomputed with pinned firoorg/firo 88d16dc7; terminal epoch 650, original height retained
  // for the ProgPoW program period.
  vector("firopow", 1326124, "recorded-mainnet h1326124",
    "308c3193f94225113edb4a8727a753c10b97dff393eda9b227a880208768f1814529c42000006f2e",
    "60c1108b120370ec1840d8464c2653872a6235d3dd9c51aacb177f8c9a50904c " +
      "c86cf08db2d1adf4855ab0b782d06ce7b6ad815b7b570c40d540c04afed65042"),
  // Deterministic post-fork boundary vector: zero header, nonce 1, and height 1205100.
  // Pinned firoorg/firo 88d16dc7 uses terminal epoch 650; GPU-only because the dataset is large.
  vector("firopow", 1205100, "synthetic post-fork h1205100",
    "00000000000000000000000000000000000000000000000000000000000000000100000000000000",
    "d0c49015e0882a9301ee6abcac9c12480de2aad70b0014b27f2e530e44dcdc52 " +
      "fc7f6f7f5ececb99fd42beb2fbd47aa31bee1c1e1bad781fe75349fddd343408"),
  // EvrProgPow (Evrmore): KawPoW with epoch=12000, period=3, "EVRMORE-PROGPOW" seal magic, and
  // chfast/EIP-1057 DAG sizing with a 3 GiB init. Vectors generated from the EvrmoreOrg/cpp-evrprogpow
  // reference (the repo's committed vectors are STALE classic-ProgPoW copies -- do not use those).
  // header_hash = 000102..1f, nonce u64 0x0102030405060708 -> blob LE "0807060504030201".
  // expected = "<final_hash> <mix_hash>". height 0 = epoch 0 (3 GiB DAG): clears seal + sizing.
  vector("evrprogpow", 0, "",
    sequentialHeader + "0807060504030201",
    "d812833c51da91c0e217e2d02b01cb37f4361f7293fe3abc018a5a39ad0c037f " +
      "0135e22005ad373005c518a9f68099ffff8f698af61580495b620ef2fbe6380f",
    "72bb4607f05a34b791c9974e080764b7db976b7b21b5a8a5a3e3c8d271d1819a " +
      "c9fdcdb3d7fcee061aebc77a9caeb5c729d07f3e8510b7fe5c21fa858857d3c5"),
  // REAL accepted share captured live from Mining4People (us-east.mining4people.com:24173 TLS),
  // 2026-06-17, height 1896108 = epoch 158 (mainnet-scale ~4 GiB DAG). The pool ACCEPTED this share
  // (consensus-validated) AND it reproduces offline -> the strongest end-to-end vector: real job
  // header, real winning nonce, mainnet DAG. Submitted nonce 0xb8c700003165dfca stored little-endian
  // in the blob (b8c70000 = pool extranonce high bytes). See logs/evrprogpow_live_captured_shares.log.
  vector("evrprogpow", 1896108, "recorded-share h1896108",
    "bb9c2f5035d8ad57359cab200094105e233e1c0e42ae1baf9568b710faba0c6ccadf65310000c7b8",
    "000000044f87561c07bf42dca0c22211319d29fffcf95988e94c4791f4628f6d " +
      "fec20ef703aa7e02ec069d1f392c2e73236ed4116f44650e108405b53382916b"),
  // MeowPow (Meowcoin): KawPoW with a SHORTER ProgPoW inner loop (REGS 16, CNT_CACHE 6, CNT_MATH 9),
  // period 6, epoch 7500, the "MEOWCOINMEOWPOW" seal magic, AND a one-time epoch-110 "dag change"
  // (block 825000): at epoch >= 110 the DATASET+CACHE SIZES use a 4x-scaled epoch (epoch*4) while the
  // keccak seed keeps the real epoch -- so this block sits exactly on the fork and is the strongest
  // guard for it. REAL mainnet block 825000 = epoch 110 -> meow_epoch 440 -> ~4.4 GiB DAG (network-
  // consensus-validated). blob = 32-byte header_hash + 8-byte nNonce64 0xdcc1030548373115 stored
  // LITTLE-ENDIAN (153137480503c1dc). expected = "<final_hash/powhash> <mix_hash>" (display/BE).
  vector("meowpow", 825000, "",
    "ae601a830bf62cd859802ad2a4a0b3748d5ca37cbd06722759ee3eb27776316a153137480503c1dc",
    "00000000002ae4fd9e99671d5af0d2a22aa65a3b5efb1febc0b838b22af798f5 " +
      "fddd5a68df54c35c14e5a2eacaf123ee561d01eb6257bd618316265b0b52665b"),
  // MeowPow epoch-0 sanity vector. CPU coverage uses compact data while exercising the same
  // MeowPow-specific ProgPoW shape and seal; physical GPUs retain the consensus dataset.
  vector("meowpow", 0, "",
    sequentialHeader + "0100000000000000",
    "9cdf1d91320fd51404860aa692cbcca0ecf4a40e3f8b7f4eeff325612f344c76 " +
      "80e1899bacd477a2efe2ce5994f784206612802626675b9287bc045a0c7eb425",
    "edfdd011449d92655d9b2e52813f5a640ddba397b2e52738ed6c9fe780f4ffd6 " +
      "b25808c6cc2a6f12631530e9294d47bc78dae965b3989a102ff141326194be7c"),
  // ProgPowZ (Zano): ProgPoW 0.9.2 with Zano's math numbering (add = case 2). REAL mainnet block 3957880 = epoch 131
  // (2.02 GiB DAG): the block hashing blob with nonce 0 hashes to this header (keccak-256), and the block's nonce
  // 0x97c8dc8b7e51a8b9 is stored little-endian. Its hash meets the block's difficulty 11474281723403; without Zano's
  // numbering it does not. Expected values: own independent CPU implementation of ProgPoW 0.9.2.
  vector("progpowz", 3957880, "mainnet block 3957880",
    "76dac0560240227a80590dfad239da2e9efd0117fa7f54c5b22de71be3a35d2db9a8517e8bdcc897",
    "000000000003490cf111ef668d036c5af99e0f3c369dfd5cc5651f035631d8f2 " +
      "4ad5f5e80f6e56517a4b870fe9e19d3242b85fadafa1a9e033db29dc1b16fd0e"),
  // ProgPowZ epoch-0 vector (header 000102..1f, nonce 1). CPU coverage uses the compact data of the other variants.
  // Both values come from the independent CPU implementation that reproduces block 3957880.
  vector("progpowz", 0, "",
    sequentialHeader + "0100000000000000",
    "2640e6ea17811079f13cec31810cdeed814d786afe52687d13e00f5104cff9fd " +
      "15fc478e3a94469400cd638be4fb61ef2b687238ab976fa2ffea3191244b7200",
    "500f928cf40e7b104e266ab682e34292b13142173d3e9e998a85041bbd3080d9 " +
      "bb284b2d3bcede83d73f3a7ec27cc54c4724ae17e0262484f55723e8312d0307"),
  // ProgPow (Epic Cash): ProgPoW 0.9.2 with the standard math numbering. Vectors are the test vectors of the
  // progpow-rust crate pinned by the Epic node (EpicCash/progpow-rust 7a10ab82, res/progpow_testvectors.json); each
  // header is the previous final hash. The CPU fixture's compact value comes from an independent CPU implementation
  // that reproduces all twelve of them.
  vector("progpow", 0, "",
    "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
    "63155f732f2bf556967f906155b510c917e48e99685ead76ea83f4eca03ab12b " +
      "faeb1be51075b03a4ff44b335067951ead07a3b078539ace76fd56fc410557a3",
    "b3dc72bac12908d19347eda9473cb2e00b87d4d631e750e0baead77c7de6ac1f " +
      "1cb5329bdecd61d7ecacde5f7a76bc47f568b2c7748760b3c193797b96f149bf"),
  // First height of the second period (nonce 0x00000000076e482e).
  vector("progpow", 50, "",
    "9e7248f20914913a73d80a70174c331b1d34f260535ac3631d770e656b5dd9222e486e0700000000",
    "de37e1824c86d35d154cf65a88de6d9286aec4f7f10c3fc9f0fa1bcc2687188d " +
      "c7340542c2a06b3a7dc7222635f7cd402abf8b528ae971ddac6bbe2b0c7cb518"),
  // First height of epoch 1 (nonce 0x005db8607994ff30).
  vector("progpow", 30000, "",
    "d34519f72c97cae8892c277776259db3320820cb5279a299d0ef1e155e5c645430ff947960b85d00",
    "8b6ce5da0b06d18db7bd8492d9e5717f8b53e7e098d9fef7886d58a6e913ef64 " +
      "f1c2c7c32266af9635462e6ce1c98ebe4e7e3ecab7a38aaabfbf2e731e0fbff4"),
];
