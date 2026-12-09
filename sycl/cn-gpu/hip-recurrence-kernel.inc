R"HIP(
// cn/gpu recurrence for gfx12 as a runtime-compiled HIP kernel: the same lanes, local-memory layout, barriers and
// operation order as the SYCL recurrence in cn-gpu.cpp (two 16-lane hashes per 32-lane workgroup). It exists so the
// recurrence can be compiled without LLVM's post-RA scheduler, whose instruction order costs about 3 % of its cycles
// on the RX 9060 XT; AdaptiveCpp's JIT takes no LLVM options. The host prepends CN_MEMORY4, CN_GPU_ITER, CN_GPU_MASK.
typedef unsigned int u32;
struct f4 {
  float x, y, z, w;
};
__device__ __forceinline__ f4 operator*(f4 a, f4 b) { return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
__device__ __forceinline__ f4 operator+(f4 a, f4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
__device__ __forceinline__ f4 operator-(f4 a, f4 b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
__device__ __forceinline__ f4 operator/(f4 a, f4 b) { return {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; }
__device__ __forceinline__ f4 splat(float v) { return {v, v, v, v}; }
__device__ __forceinline__ float and_or(float v, u32 a, u32 o) { return __uint_as_float((__float_as_uint(v) & a) | o); }
__device__ __forceinline__ f4 and_or_ps(f4 x, u32 a, u32 o) {
  return {and_or(x.x, a, o), and_or(x.y, a, o), and_or(x.z, a, o), and_or(x.w, a, o)};
}
__device__ __forceinline__ f4 fma_break(f4 x) { return and_or_ps(x, 0xFEFFFFFFu, 0x00800000u); }

__device__ __forceinline__ void sub_round(f4 n0, f4 n1, f4 n2, f4 n3, f4 rnd_c, f4* pn, f4* pd, f4* pc) {
  const f4 nn2 = n0 * *pc;
  const f4 nn = fma_break((n1 + *pc) * (nn2 * nn2));
  *pn = *pn + nn;
  const f4 dd2 = n2 * *pc;
  const f4 dd = fma_break((n3 - *pc) * (dd2 * dd2));
  *pd = *pd + dd;
  *pc = ((*pc + rnd_c) + splat(0.734375f)) + and_or_ps(nn + dd, 0x807FFFFFu, 0x40000000u);
}

__device__ __forceinline__ void round_compute(f4 n0, f4 n1, f4 n2, f4 n3, f4 rnd_c, f4* pc, f4* pr) {
  f4 n = splat(0.0f), d = splat(0.0f);
  sub_round(n0, n1, n2, n3, rnd_c, &n, &d, pc);
  sub_round(n1, n2, n3, n0, rnd_c, &n, &d, pc);
  sub_round(n2, n3, n0, n1, rnd_c, &n, &d, pc);
  sub_round(n3, n0, n1, n2, rnd_c, &n, &d, pc);
  sub_round(n3, n2, n1, n0, rnd_c, &n, &d, pc);
  sub_round(n2, n1, n0, n3, rnd_c, &n, &d, pc);
  sub_round(n1, n0, n3, n2, rnd_c, &n, &d, pc);
  sub_round(n0, n3, n2, n1, rnd_c, &n, &d, pc);
  *pr = *pr + n / and_or_ps(d, 0xFF7FFFFFu, 0x40000000u);
}

__device__ __forceinline__ f4 load4(const int* v) { return {(float)v[0], (float)v[1], (float)v[2], (float)v[3]}; }

extern "C" __global__ __launch_bounds__(32) void cn_gpu_recurrence(const u32* __restrict__ spads4,
                                                                    int* __restrict__ lpads4) {
  __shared__ int vi0[128];
  __shared__ int vi1[128];
  __shared__ float vf0[128];
  constexpr unsigned char lanes[16][4] = {{0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1}, {1, 0, 2, 3},
                                          {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0}, {2, 1, 0, 3}, {2, 0, 3, 1},
                                          {2, 3, 1, 0}, {2, 3, 0, 1}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 0, 1, 2},
                                          {3, 0, 2, 1}};
  constexpr float counts[16] = {1.34375f,   1.28125f,   1.359375f,  1.3671875f, 1.4296875f, 1.3984375f,
                                1.3828125f, 1.3046875f, 1.4140625f, 1.2734375f, 1.2578125f, 1.2890625f,
                                1.3203125f, 1.3515625f, 1.3359375f, 1.4609375f};
  const u32 lid = threadIdx.x, sub = lid >> 4, l = lid & 15, base32 = sub * 64, ld = l / 4, lm = l % 4;
  const unsigned long long group_hash = (unsigned long long)blockIdx.x * 2 + sub;
  int* const lpad = lpads4 + group_hash * CN_MEMORY4;
  u32 s = spads4[group_hash * 50] >> 8;
  f4 sf = splat(0.0f);
  int* const vi4 = vi0 + base32;
  int* const vo4 = vi1 + base32;
  float* const vf4 = vf0 + base32;
  const u32 b = ld * 16 + lm;  // this lane's interleaved column for the reductions
  const float cnt = counts[l];
  for (u32 i = 0; i < CN_GPU_ITER; ++i) {
    int* const p = (int*)((unsigned char*)lpad + (s & CN_GPU_MASK) + ld * 16);
    const int xi = p[lm];
    vi4[l] = xi;
    __syncthreads();
    {
      const f4 n0 = load4(vi4 + 4 * lanes[l][0]), n1 = load4(vi4 + 4 * lanes[l][1]),
               n2 = load4(vi4 + 4 * lanes[l][2]), n3 = load4(vi4 + 4 * lanes[l][3]);
      f4 c = splat(cnt), r = splat(0.0f);
      for (int k = 0; k < 4; ++k) round_compute(n0, n1, n2, n3, sf, &c, &r);
      const f4 r2 = and_or_ps(r, 0x807FFFFFu, 0x40000000u);
      vf4[4 * l] = r2.x;
      vf4[4 * l + 1] = r2.y;
      vf4[4 * l + 2] = r2.z;
      vf4[4 * l + 3] = r2.w;
      const f4 m = r2 * splat(536870880.0f);
      u32 o[4] = {(u32)__float2int_rn(m.x), (u32)__float2int_rn(m.y), (u32)__float2int_rn(m.z),
                  (u32)__float2int_rn(m.w)};
      if (lm != 0) {  // rotate the 128-bit result right by lm bytes
        const u32 right = 8 * lm, left = 32 - right;
        const u32 t0 = (o[0] >> right) | (o[1] << left), t1 = (o[1] >> right) | (o[2] << left),
                  t2 = (o[2] >> right) | (o[3] << left), t3 = (o[3] >> right) | (o[0] << left);
        o[0] = t0;
        o[1] = t1;
        o[2] = t2;
        o[3] = t3;
      }
      vo4[4 * l] = (int)o[0];
      vo4[4 * l + 1] = (int)o[1];
      vo4[4 * l + 2] = (int)o[2];
      vo4[4 * l + 3] = (int)o[3];
    }
    __syncthreads();
    const int xo = vo4[b] ^ vo4[b + 4] ^ vo4[b + 8] ^ vo4[b + 12];
    p[lm] = xo ^ xi;
    vi4[l] = xo;
    vi4[16 + l] = __float_as_int((vf4[b] + vf4[b + 4]) + (vf4[b + 8] + vf4[b + 12]));
    __syncthreads();
    {
      // Second stage: completed first-stage values for indices below 16, the untouched tail from the raw buffers.
      const auto lf = [&](u32 index) { return index < 16 ? __int_as_float(vi4[16 + index]) : vf4[index]; };
      const auto li = [&](u32 index) { return index < 16 ? vi4[index] : vo4[index]; };
      const float xf = fabsf((lf(b) + lf(b + 4)) + (lf(b + 8) + lf(b + 12)));
      const int staged = vi4[l] ^ li(l + 4) ^ li(l + 8) ^ li(l + 12);
      vo4[l] = staged ^ (int)(xf * 16777216.0f);
      vf4[l] = xf * 0.015625f;
    }
    __syncthreads();
    sf = {vf4[0], vf4[1], vf4[2], vf4[3]};
    s = (u32)(vo4[0] ^ vo4[1] ^ vo4[2] ^ vo4[3]);
  }
}
)HIP"
