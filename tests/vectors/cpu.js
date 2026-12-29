"use strict";

/** @param {string} str @param {number} n */
function dup(str, n) { return Array(n).fill(str).join(" "); }

/** @param {string} algo @param {number} count @param {string} digest
 * @param {string} blob_hex @param {string} [seed_hex] */
function cpuVector(algo, count, digest, blob_hex, seed_hex) {
  const dev = "cpu*" + count;
  return {
    name: algo + " " + dev,
    job: { algo, dev, blob_hex, ...(seed_hex === undefined ? {} : { seed_hex }) },
    expected: dup(digest, count),
  };
}

module.exports = [
  ...Object.entries({
    "rx/0": "38f638606c730dd6f271d037556b83988c71acc6980e22e25271b22389ecfce6",
    "rx/2": "ad6eff4f6d8a301b40183174edb4cf72b85caa65e8e5616354c92a2607022712",
    "rx/wow": "15c9bd99b3180ab256e89beecaf7b693abb7cdb0d1dfe30020c72f0c70b904ce",
  }).map(([ algo, digest ]) => cpuVector(algo, 2, digest, "5468697320697320612074657374")),
  cpuVector("panthera", 2, "1805aa4fd26f5686dada26d9e16ccb290811b2a79404fdd1064f1ca092902212",
    "786d7269672d6d6f2d636865636b2d68617368657320696e7075742041",
    "786d7269672d6d6f2d636865636b2d6861736865732073656564"),
  cpuVector("ghostrider", 8, "84402e62b6bedafcd65f6ba13b59ff19ad7f273900c59fa49bfbb5f67e10030f",
    "000000208c246d0b90c3b389c4086e8b672ee040d64db5b9648527133e217fbfa48da64c0f3c0a0b" +
    "0e8350800568b40fbb323ac3ccdf2965de51b9aa" +
    "eb939b4f11ff81c49b74a16156ff251c00000000"),
  // 64 rows fill one bank-replicated AES work-group on CUDA SM 7.0+ (sycl/cn-gpu/cn-gpu.cpp).
  ...[ 8, 64, 1 ].map(intensity => {
    const dev = `gpu1*[intensity=${intensity}]`;
    return {
      name: (intensity === 1 ? "cn/gpu odd batch " : "cn/gpu ") + dev,
      gpu: true,
      ...(intensity === 8 ? { syclCpu: true } : {}),
      job: { algo: "cn/gpu", dev },
      expected: dup("e55cb23e51649a59b127b96b515f2bf7bfea199741a0216cf838ded06eff82df", intensity),
    };
  }),
];
