/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define _VM_KERNEL_ 1
#include "isa.h"
#include "vm_gpu.h"

namespace dvm::gpu {
namespace {

constexpr uint32_t kInvalidTile = 0xffffffffu;

__device__ __forceinline__ uint32_t AlignUp32(uint32_t x) { return (x + 31u) & ~31u; }

enum GpuRoundMode { kGpuRoundCacheLoad, kGpuRoundCacheStore, kGpuRoundStoreAtomic, kGpuRoundCacheNone };

// Kept in sync with RoundUpTileIdx() in src/vm_aiv.h.
template <GpuRoundMode mode>
__device__ __forceinline__ uint32_t RoundUpTileIdxGpu(uint32_t tile_idx, uint32_t round_rank,
                                                      const uint64_t *rounds) {
  if (round_rank == 1) {
    uint32_t r1 = static_cast<uint32_t>(rounds[0]);
    uint32_t r_tile_idx = tile_idx / r1;
    if (mode == kGpuRoundCacheLoad) {
      return r_tile_idx;
    } else if (mode == kGpuRoundCacheStore) {
      return r_tile_idx * r1 == tile_idx ? r_tile_idx : kInvalidTile;
    } else if (mode == kGpuRoundStoreAtomic) {
      return r_tile_idx * r1 + r1 - 1 == tile_idx ? r_tile_idx : kInvalidTile;
    }
    return r_tile_idx;
  } else if (round_rank == 2) {
    uint2 r2_r1 = *reinterpret_cast<const uint2 *>(rounds);
    uint32_t r1 = r2_r1.x;
    uint32_t r2 = r2_r1.y;
    uint32_t p1 = tile_idx / r1;
    if (mode == kGpuRoundCacheStore) {
      uint32_t align = p1 * r1;
      return tile_idx < align + r2 ? p1 * r2 + tile_idx - align : kInvalidTile;
    }
    return p1 * r2 + tile_idx % r2;
  } else if (round_rank == 3) {
    uint2 r2_r1 = *reinterpret_cast<const uint2 *>(rounds);
    uint32_t r1 = r2_r1.x;
    uint32_t r2 = r2_r1.y;
    uint32_t r3 = static_cast<uint32_t>(rounds[1]);
    uint32_t p0 = tile_idx / r1;
    uint32_t p1 = p0 * r2;
    uint32_t p2 = tile_idx % (r2 * r3);
    uint32_t p3 = p2 / r3;
    if (mode == kGpuRoundCacheLoad) {
      return p1 + p3;
    } else if (mode == kGpuRoundCacheStore) {
      return (tile_idx < p0 * r1 + r2 * r3) && (p3 * r3 == p2) ? p1 + p3 : kInvalidTile;
    } else if (mode == kGpuRoundStoreAtomic) {
      return p3 * r3 + r3 - 1 == p2 ? p1 + p3 : kInvalidTile;
    }
    return p1 + p3;
  } else {
    uint2 r2_r1 = *reinterpret_cast<const uint2 *>(rounds);
    uint2 r4_r3 = *reinterpret_cast<const uint2 *>(rounds + 1);
    uint32_t r1 = r2_r1.x;
    uint32_t r2 = r2_r1.y;
    uint32_t r3 = r4_r3.x;
    uint32_t r4 = r4_r3.y;
    uint32_t p0 = tile_idx / r1;
    uint32_t p1 = tile_idx % (r2 * r3);
    uint32_t p2 = p1 / r3;
    if (mode == kGpuRoundCacheStore) {
      return (tile_idx < p0 * r1 + r2 * r3) && (p1 < p2 * r3 + r4)
               ? (p0 * r2 + p2) * r4 + p1 - p2 * r3
               : kInvalidTile;
    }
    return (p0 * r2 + p2) * r4 + tile_idx % r4;
  }
}

struct VmCtx {
  uint8_t *ub;
};

__device__ __forceinline__ uint32_t NarrowU32(uint64_t v) { return static_cast<uint32_t>(v); }

template <typename F>
__device__ __forceinline__ void ParallelFor(uint32_t count, F f) {
  for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
    f(i);
  }
}

template <uint32_t Width, typename T>
__device__ __forceinline__ T SubWarpReduceSum(T value, unsigned mask) {
#pragma unroll
  for (uint32_t offset = Width >> 1; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset, Width);
  }
  return value;
}

__device__ __forceinline__ double WarpReduceSum(double value) {
  return SubWarpReduceSum<32>(value, __activemask());
}

__device__ __forceinline__ double BlockReduceSum(double value, double *scratch) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t warp_count = (blockDim.x + 31u) >> 5;
  value = WarpReduceSum(value);
  if (lane == 0) {
    scratch[warp] = value;
  }
  __syncthreads();
  value = threadIdx.x < warp_count ? scratch[threadIdx.x] : 0.0;
  __syncthreads();
  if (warp == 0) {
    value = WarpReduceSum(value);
  }
  return value;
}

template <typename T>
__device__ __forceinline__ T *UBPtr(VmCtx &ctx, uint32_t off) {
  return reinterpret_cast<T *>(ctx.ub + off);
}

template <typename T>
__device__ __forceinline__ const T *UBCPtr(const VmCtx &ctx, uint32_t off) {
  return reinterpret_cast<const T *>(ctx.ub + off);
}

__device__ __forceinline__ float F16ToF32(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ uint16_t F32ToF16(float v) { return __half_as_ushort(__float2half_rn(v)); }

__device__ __forceinline__ float BF16ToF32(uint16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t F32ToBF16(float v) {
  uint32_t u = __float_as_uint(v);
  // Rounding a NaN payload as an integer can carry into the sign bit or truncate it to infinity.
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return 0x7fc0u;
  }
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

struct F32Tag {
  using S = float;
  using scalar_t = float;
  __device__ __forceinline__ static float get(const S *p, uint32_t i) { return p[i]; }
  __device__ __forceinline__ static void set(S *p, uint32_t i, float v) { p[i] = v; }
};

struct F16Tag {
  using S = uint16_t;
  using scalar_t = float;
  __device__ __forceinline__ static float get(const S *p, uint32_t i) { return F16ToF32(p[i]); }
  __device__ __forceinline__ static void set(S *p, uint32_t i, float v) { p[i] = F32ToF16(v); }
};

struct BF16Tag {
  using S = uint16_t;
  using scalar_t = float;
  __device__ __forceinline__ static float get(const S *p, uint32_t i) { return BF16ToF32(p[i]); }
  __device__ __forceinline__ static void set(S *p, uint32_t i, float v) { p[i] = F32ToBF16(v); }
};

struct I32Tag {
  using S = int32_t;
  using scalar_t = int32_t;
  __device__ __forceinline__ static int32_t get(const S *p, uint32_t i) { return p[i]; }
  __device__ __forceinline__ static void set(S *p, uint32_t i, int32_t v) { p[i] = v; }
};

struct BoolTag {
  using S = uint8_t;
  using scalar_t = uint8_t;
  __device__ __forceinline__ static uint8_t get(const S *p, uint32_t i) { return p[i]; }
  __device__ __forceinline__ static void set(S *p, uint32_t i, uint8_t v) { p[i] = v; }
};

struct Bf16x2 {
  uint32_t bits;
};

template <typename T>
struct Is16BitTag {
  static constexpr bool value = false;
};
template <>
struct Is16BitTag<F16Tag> {
  static constexpr bool value = true;
};
template <>
struct Is16BitTag<BF16Tag> {
  static constexpr bool value = true;
};

template <typename A, typename B>
struct SameType {
  static constexpr bool value = false;
};
template <typename A>
struct SameType<A, A> {
  static constexpr bool value = true;
};

__device__ __forceinline__ uint32_t Half2Bits(__half2 v) {
  union {
    __half2 h;
    uint32_t u;
  } c;
  c.h = v;
  return c.u;
}

__device__ __forceinline__ __half2 Half2FromBits(uint32_t u) {
  union {
    __half2 h;
    uint32_t u;
  } c;
  c.u = u;
  return c.h;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ __nv_bfloat162 Bf16x2ToNative(Bf16x2 v) {
  __nv_bfloat162_raw raw;
  raw.x = static_cast<unsigned short>(v.bits & 0xffffu);
  raw.y = static_cast<unsigned short>(v.bits >> 16);
  return __nv_bfloat162(raw);
}

__device__ __forceinline__ Bf16x2 Bf16x2FromNative(__nv_bfloat162 v) {
  __nv_bfloat162_raw raw = static_cast<__nv_bfloat162_raw>(v);
  return Bf16x2{static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16)};
}

#endif

__device__ __forceinline__ float2 PackedToFloat2(__half2 v) { return __half22float2(v); }
__device__ __forceinline__ float2 PackedToFloat2(Bf16x2 v) {
  return make_float2(BF16ToF32(static_cast<uint16_t>(v.bits)),
                     BF16ToF32(static_cast<uint16_t>(v.bits >> 16)));
}
__device__ __forceinline__ __half2 PackedFromFloat2(float x, float y) { return __floats2half2_rn(x, y); }
__device__ __forceinline__ Bf16x2 PackedFromFloat2Bf16(float x, float y) {
  uint32_t lo = static_cast<uint32_t>(F32ToBF16(x));
  uint32_t hi = static_cast<uint32_t>(F32ToBF16(y));
  return Bf16x2{lo | (hi << 16)};
}

template <typename Pack>
struct PackedSplat;
template <>
struct PackedSplat<__half2> {
  __device__ __forceinline__ static __half2 apply(float scalar) {
    return __half2half2(__float2half_rn(scalar));
  }
};
template <>
struct PackedSplat<Bf16x2> {
  __device__ __forceinline__ static Bf16x2 apply(float scalar) {
    uint32_t bits = static_cast<uint32_t>(F32ToBF16(scalar));
    return Bf16x2{bits | (bits << 16)};
  }
};

template <typename Tag>
struct PackedTraits;

template <>
struct PackedTraits<F16Tag> {
  using Pack = __half2;
  static constexpr uint32_t kTrueLane = 0x3c00u;
  __device__ __forceinline__ static Pack load(const uint16_t *p, uint32_t i) {
    return *reinterpret_cast<const __half2 *>(p + 2 * i);
  }
  __device__ __forceinline__ static void store(uint16_t *p, uint32_t i, Pack v) {
    *reinterpret_cast<__half2 *>(p + 2 * i) = v;
  }
  __device__ __forceinline__ static uint32_t load_bits(const uint16_t *p, uint32_t i) {
    return *reinterpret_cast<const uint32_t *>(p + 2 * i);
  }
  __device__ __forceinline__ static void store_bits(uint16_t *p, uint32_t i, uint32_t bits) {
    *reinterpret_cast<uint32_t *>(p + 2 * i) = bits;
  }
  __device__ __forceinline__ static Pack splat(float scalar) { return PackedSplat<Pack>::apply(scalar); }
  __device__ __forceinline__ static float2 to_float2(Pack v) { return PackedToFloat2(v); }
};

template <>
struct PackedTraits<BF16Tag> {
  using Pack = Bf16x2;
  static constexpr uint32_t kTrueLane = 0x3f80u;
  __device__ __forceinline__ static Pack load(const uint16_t *p, uint32_t i) {
    return Bf16x2{*reinterpret_cast<const uint32_t *>(p + 2 * i)};
  }
  __device__ __forceinline__ static void store(uint16_t *p, uint32_t i, Pack v) {
    *reinterpret_cast<uint32_t *>(p + 2 * i) = v.bits;
  }
  __device__ __forceinline__ static uint32_t load_bits(const uint16_t *p, uint32_t i) {
    return *reinterpret_cast<const uint32_t *>(p + 2 * i);
  }
  __device__ __forceinline__ static void store_bits(uint16_t *p, uint32_t i, uint32_t bits) {
    *reinterpret_cast<uint32_t *>(p + 2 * i) = bits;
  }
  __device__ __forceinline__ static Pack splat(float scalar) { return PackedSplat<Pack>::apply(scalar); }
  __device__ __forceinline__ static float2 to_float2(Pack v) { return PackedToFloat2(v); }
};

__device__ __forceinline__ uint16_t AbsLaneF16(uint16_t v) {
  uint16_t a = static_cast<uint16_t>(v & 0x7fffu);
  if ((a & 0x7c00u) == 0x7c00u && (a & 0x03ffu) != 0) {
    return 0x7fffu;
  }
  return a;
}

__device__ __forceinline__ uint32_t IsFiniteLaneF16(uint32_t lane) {
  return (lane & 0x7c00u) != 0x7c00u ? 0x3c00u : 0u;
}

__device__ __forceinline__ uint32_t IsFiniteLaneBF16(uint32_t lane) {
  return (lane & 0x7f80u) != 0x7f80u ? 0x3f80u : 0u;
}

// Binary functors.  F16/BF16 tags expose float to the scalar functor and
// packed overloads for the 16-bit pair path.
struct AddOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return a + b;
  }
  __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b) const { return __hadd2(a, b); }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a, Bf16x2 b) const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return Bf16x2FromNative(__hadd2(Bf16x2ToNative(a), Bf16x2ToNative(b)));
#else
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2Bf16(x.x + y.x, x.y + y.y);
#endif
  }
};
struct SubOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return a - b;
  }
  __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b) const { return __hsub2(a, b); }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a, Bf16x2 b) const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return Bf16x2FromNative(__hsub2(Bf16x2ToNative(a), Bf16x2ToNative(b)));
#else
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2Bf16(x.x - y.x, x.y - y.y);
#endif
  }
};
struct MulOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return a * b;
  }
  __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b) const { return __hmul2(a, b); }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a, Bf16x2 b) const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return Bf16x2FromNative(__hmul2(Bf16x2ToNative(a), Bf16x2ToNative(b)));
#else
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2Bf16(x.x * y.x, x.y * y.y);
#endif
  }
};
struct DivOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return a / b;
  }
  __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b) const {
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2(x.x / y.x, x.y / y.y);
  }
};
// An unordered comparison already selects a NaN on the right. Preserve a NaN on the left too.
struct MinOp {
  __device__ __forceinline__ float operator()(float a, float b) const {
    return (isnan(a) || a < b) ? a : b;
  }
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return a < b ? a : b;
  }
  __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b) const {
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2((*this)(x.x, y.x), (*this)(x.y, y.y));
  }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a, Bf16x2 b) const {
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2Bf16((*this)(x.x, y.x), (*this)(x.y, y.y));
  }
};
struct MaxOp {
  __device__ __forceinline__ float operator()(float a, float b) const {
    return (isnan(a) || a > b) ? a : b;
  }
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return a > b ? a : b;
  }
  __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b) const {
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2((*this)(x.x, y.x), (*this)(x.y, y.y));
  }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a, Bf16x2 b) const {
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2Bf16((*this)(x.x, y.x), (*this)(x.y, y.y));
  }
};
struct DivLeftOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return b / a;
  }
  __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b) const {
    float2 x = PackedToFloat2(a), y = PackedToFloat2(b);
    return PackedFromFloat2(y.x / x.x, y.y / x.y);
  }
};
struct AndOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return static_cast<T>((a != T(0)) && (b != T(0)));
  }
};
struct OrOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T b) const {
    return static_cast<T>((a != T(0)) || (b != T(0)));
  }
};
struct PowOp {
  __device__ __forceinline__ float operator()(float a, float b) const { return powf(a, b); }
};

struct SqrtOp {
  __device__ __forceinline__ float operator()(float a) const { return sqrtf(a); }
  __device__ __forceinline__ __half2 operator()(__half2 a) const { return h2sqrt(a); }
};
struct AbsFOp {
  __device__ __forceinline__ float operator()(float a) const { return fabsf(a); }
  __device__ __forceinline__ __half2 operator()(__half2 a) const {
    uint32_t bits = Half2Bits(a);
    uint32_t lo = AbsLaneF16(static_cast<uint16_t>(bits));
    uint32_t hi = AbsLaneF16(static_cast<uint16_t>(bits >> 16));
    return Half2FromBits(lo | (hi << 16));
  }
};
struct AbsIOp {
  __device__ __forceinline__ int32_t operator()(int32_t a) const {
    return a < 0 ? static_cast<int32_t>(0u - static_cast<uint32_t>(a)) : a;
  }
};
struct LogOp {
  __device__ __forceinline__ float operator()(float a) const { return logf(a); }
  __device__ __forceinline__ __half2 operator()(__half2 a) const { return h2log(a); }
};
struct ExpOp {
  __device__ __forceinline__ float operator()(float a) const { return expf(a); }
  __device__ __forceinline__ __half2 operator()(__half2 a) const { return h2exp(a); }
};
struct TanhOp {
  __device__ __forceinline__ float operator()(float a) const { return tanhf(a); }
  __device__ __forceinline__ __half2 operator()(__half2 a) const {
    float2 f = PackedToFloat2(a);
    return PackedFromFloat2(tanhf(f.x), tanhf(f.y));
  }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a) const {
    float2 f = PackedToFloat2(a);
    return PackedFromFloat2Bf16(tanhf(f.x), tanhf(f.y));
  }
};
struct SigmoidOp {
  __device__ __forceinline__ float operator()(float a) const { return 1.0f / (1.0f + expf(-a)); }
  __device__ __forceinline__ __half2 operator()(__half2 a) const {
    float2 f = PackedToFloat2(a);
    return PackedFromFloat2(1.0f / (1.0f + expf(-f.x)), 1.0f / (1.0f + expf(-f.y)));
  }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a) const {
    float2 f = PackedToFloat2(a);
    return PackedFromFloat2Bf16(1.0f / (1.0f + expf(-f.x)), 1.0f / (1.0f + expf(-f.y)));
  }
};
struct RoundOp {
  __device__ __forceinline__ float operator()(float a) const { return nearbyintf(a); }
};
struct RoundHalfOp {
  __device__ __forceinline__ float operator()(float a) const { return F16ToF32(F32ToF16(a)); }
};
struct FloorOp {
  __device__ __forceinline__ float operator()(float a) const { return floorf(a); }
};
struct CeilOp {
  __device__ __forceinline__ float operator()(float a) const { return ceilf(a); }
};
struct TruncOp {
  __device__ __forceinline__ float operator()(float a) const { return truncf(a); }
};
struct IsFiniteOp {
  __device__ __forceinline__ float operator()(float a) const { return isfinite(a) ? 1.0f : 0.0f; }
  __device__ __forceinline__ __half2 operator()(__half2 a) const {
    uint32_t bits = Half2Bits(a);
    uint32_t lo = IsFiniteLaneF16(bits & 0xffffu);
    uint32_t hi = IsFiniteLaneF16((bits >> 16) & 0xffffu);
    return Half2FromBits(lo | (hi << 16));
  }
  __device__ __forceinline__ Bf16x2 operator()(Bf16x2 a) const {
    uint32_t lo = IsFiniteLaneBF16(a.bits & 0xffffu);
    uint32_t hi = IsFiniteLaneBF16((a.bits >> 16) & 0xffffu);
    return Bf16x2{lo | (hi << 16)};
  }
};
struct NotBoolOp {
  __device__ __forceinline__ uint8_t operator()(uint8_t a) const { return a == 0 ? 1 : 0; }
};

// Cast functors.
struct CvtF32ToF16 {
  __device__ __forceinline__ uint16_t operator()(float x) const { return F32ToF16(x); }
};
struct CvtF32ToBF16 {
  __device__ __forceinline__ uint16_t operator()(float x) const { return F32ToBF16(x); }
};
struct CvtF32ToI32 {
  __device__ __forceinline__ int32_t operator()(float x) const { return static_cast<int32_t>(x); }
};
struct CvtF16ToBool {
  __device__ __forceinline__ uint8_t operator()(uint16_t x) const { return F16ToF32(x) != 0.0f ? 1 : 0; }
};
struct CvtF16ToF32 {
  __device__ __forceinline__ float operator()(uint16_t x) const { return F16ToF32(x); }
};
struct CvtF16ToI32 {
  __device__ __forceinline__ int32_t operator()(uint16_t x) const { return static_cast<int32_t>(F16ToF32(x)); }
};
struct CvtBF16ToF32 {
  __device__ __forceinline__ float operator()(uint16_t x) const { return BF16ToF32(x); }
};
struct CvtBF16ToI32 {
  __device__ __forceinline__ int32_t operator()(uint16_t x) const { return static_cast<int32_t>(BF16ToF32(x)); }
};
struct CvtI32ToF16 {
  __device__ __forceinline__ uint16_t operator()(int32_t x) const {
    return F32ToF16(static_cast<float>(x));
  }
};
struct CvtI32ToF32 {
  __device__ __forceinline__ float operator()(int32_t x) const { return static_cast<float>(x); }
};
struct CvtBoolToF16 {
  __device__ __forceinline__ uint16_t operator()(uint8_t x) const {
    return F32ToF16(x != 0 ? 1.0f : 0.0f);
  }
};

template <typename T>
__device__ __forceinline__ bool CompareValue(T a, T b, int type) {
  switch (type) {
    case V_CMP_EQ:
      return a == b;
    case V_CMP_NE:
      return a != b;
    case V_CMP_GT:
      return a > b;
    case V_CMP_GE:
      return a >= b;
    case V_CMP_LT:
      return a < b;
    case V_CMP_LE:
      return a <= b;
    default:
      return false;
  }
}

template <int Type>
__device__ __forceinline__ bool CompareBitsF32(float a, float b) {
  if constexpr (Type == V_CMP_EQ) {
    return a == b;
  } else if constexpr (Type == V_CMP_NE) {
    return a != b;
  } else if constexpr (Type == V_CMP_GT) {
    return a > b;
  } else if constexpr (Type == V_CMP_GE) {
    return a >= b;
  } else if constexpr (Type == V_CMP_LT) {
    return a < b;
  } else if constexpr (Type == V_CMP_LE) {
    return a <= b;
  } else {
    return false;
  }
}

template <typename Tag, int Type>
__device__ __forceinline__ uint32_t PackedCompareMask(typename PackedTraits<Tag>::Pack a,
                                                      typename PackedTraits<Tag>::Pack b) {
  if constexpr (SameType<Tag, F16Tag>::value) {
    if constexpr (Type == V_CMP_EQ) {
      return __heq2_mask(a, b);
    } else if constexpr (Type == V_CMP_NE) {
      return __hneu2_mask(a, b);
    } else if constexpr (Type == V_CMP_GT) {
      return __hgt2_mask(a, b);
    } else if constexpr (Type == V_CMP_GE) {
      return __hge2_mask(a, b);
    } else if constexpr (Type == V_CMP_LT) {
      return __hlt2_mask(a, b);
    } else if constexpr (Type == V_CMP_LE) {
      return __hle2_mask(a, b);
    } else {
      return 0u;
    }
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 na = Bf16x2ToNative(a);
    __nv_bfloat162 nb = Bf16x2ToNative(b);
    if constexpr (Type == V_CMP_EQ) {
      return __heq2_mask(na, nb);
    } else if constexpr (Type == V_CMP_NE) {
      return __hneu2_mask(na, nb);
    } else if constexpr (Type == V_CMP_GT) {
      return __hgt2_mask(na, nb);
    } else if constexpr (Type == V_CMP_GE) {
      return __hge2_mask(na, nb);
    } else if constexpr (Type == V_CMP_LT) {
      return __hlt2_mask(na, nb);
    } else if constexpr (Type == V_CMP_LE) {
      return __hle2_mask(na, nb);
    } else {
      return 0u;
    }
#else
    float2 fa = PackedToFloat2(a);
    float2 fb = PackedToFloat2(b);
    uint32_t lo = CompareBitsF32<Type>(fa.x, fb.x) ? 0x0000ffffu : 0u;
    uint32_t hi = CompareBitsF32<Type>(fa.y, fb.y) ? 0xffff0000u : 0u;
    return lo | hi;
#endif
  }
}

template <typename Tag>
__device__ __forceinline__ uint32_t PackedMaskToBits(uint32_t mask) {
  constexpr uint32_t kTrue = PackedTraits<Tag>::kTrueLane;
  return ((mask >> 15) & 0x00010001u) * kTrue;
}

template <typename Tag, int Type>
__device__ __forceinline__ void CmpOpPacked(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t xm, uint32_t count) {
  using S = typename Tag::S;
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  const S *m = UBCPtr<S>(ctx, xm);
  const uint32_t pairs = count >> 1;
  ParallelFor(pairs, [&](uint32_t i) {
    auto a = PackedTraits<Tag>::load(n, i);
    auto b = PackedTraits<Tag>::load(m, i);
    uint32_t mask = PackedCompareMask<Tag, Type>(a, b);
    PackedTraits<Tag>::store_bits(d, i, PackedMaskToBits<Tag>(mask));
  });
}

template <typename Tag, int Type>
__device__ __forceinline__ void CmpSOpPacked(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t count,
                                             typename Tag::scalar_t scalar) {
  using S = typename Tag::S;
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  const uint32_t pairs = count >> 1;
  if constexpr (SameType<Tag, F16Tag>::value) {
    const __half2 packed_scalar = __half2half2(__float2half_rn(scalar));
    ParallelFor(pairs, [&](uint32_t i) {
      auto a = PackedTraits<Tag>::load(n, i);
      uint32_t mask = PackedCompareMask<Tag, Type>(a, packed_scalar);
      PackedTraits<Tag>::store_bits(d, i, PackedMaskToBits<Tag>(mask));
    });
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint16_t scalar_bits = __bfloat16_as_ushort(__float2bfloat16_rn(scalar));
    const Bf16x2 packed_scalar{static_cast<uint32_t>(scalar_bits) | (static_cast<uint32_t>(scalar_bits) << 16)};
    ParallelFor(pairs, [&](uint32_t i) {
      auto a = PackedTraits<Tag>::load(n, i);
      uint32_t mask = PackedCompareMask<Tag, Type>(a, packed_scalar);
      PackedTraits<Tag>::store_bits(d, i, PackedMaskToBits<Tag>(mask));
    });
#else
    ParallelFor(pairs, [&](uint32_t i) {
      float2 a = PackedTraits<Tag>::to_float2(PackedTraits<Tag>::load(n, i));
      uint32_t lo = CompareBitsF32<Type>(a.x, scalar) ? 0x0000ffffu : 0u;
      uint32_t hi = CompareBitsF32<Type>(a.y, scalar) ? 0xffff0000u : 0u;
      PackedTraits<Tag>::store_bits(d, i, PackedMaskToBits<Tag>(lo | hi));
    });
#endif
  }
}

__device__ __forceinline__ void FmaOp(VmCtx &ctx, const vFma &op) {
  float *dst = UBPtr<float>(ctx, NarrowU32(op.xd));
  const float *lhs = UBCPtr<float>(ctx, NarrowU32(op.xn));
  const float *rhs = UBCPtr<float>(ctx, NarrowU32(op.xm));
  const auto count = NarrowU32(op.count);
  const auto fma = [negate = op.negate_product](float a, float b, float c) {
    return __fmaf_rn(negate ? -a : a, b, c);
  };
  if (op.mode == vFma::kTensors) {
    const float *addend = UBCPtr<float>(ctx, op.operand);
    ParallelFor(count, [&](uint32_t i) { dst[i] = fma(lhs[i], rhs[i], addend[i]); });
  } else {
    const float scalar = __uint_as_float(op.operand);
    if (op.mode == vFma::kScalarAddend) {
      ParallelFor(count, [&](uint32_t i) { dst[i] = fma(lhs[i], rhs[i], scalar); });
    } else {
      ParallelFor(count, [&](uint32_t i) { dst[i] = fma(lhs[i], scalar, rhs[i]); });
    }
  }
}

template <typename Tag, typename F>
__device__ __forceinline__ void BinaryOp(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t xm, uint32_t count, F f) {
  using S = typename Tag::S;
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  const S *m = UBCPtr<S>(ctx, xm);
  if constexpr (Is16BitTag<Tag>::value) {
    const uint32_t pairs = count >> 1;
    ParallelFor(pairs, [&](uint32_t i) {
      auto a = PackedTraits<Tag>::load(n, i);
      auto b = PackedTraits<Tag>::load(m, i);
      PackedTraits<Tag>::store(d, i, f(a, b));
    });
    return;
  }
  ParallelFor(count, [&](uint32_t i) { Tag::set(d, i, f(Tag::get(n, i), Tag::get(m, i))); });
}

template <typename Tag, typename F>
__device__ __forceinline__ void BinarySOp(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t count,
                                          typename Tag::scalar_t scalar, F f) {
  using S = typename Tag::S;
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  if constexpr (Is16BitTag<Tag>::value) {
    using Pack = typename PackedTraits<Tag>::Pack;
    const Pack packed_scalar = PackedTraits<Tag>::splat(scalar);
    const uint32_t pairs = count >> 1;
    ParallelFor(pairs, [&](uint32_t i) {
      Pack a = PackedTraits<Tag>::load(n, i);
      PackedTraits<Tag>::store(d, i, f(a, packed_scalar));
    });
    return;
  }
  ParallelFor(count, [&](uint32_t i) { Tag::set(d, i, f(Tag::get(n, i), scalar)); });
}

template <typename Tag, typename F>
__device__ __forceinline__ void UnaryOp(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t count, F f) {
  using S = typename Tag::S;
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  if constexpr (Is16BitTag<Tag>::value) {
    const uint32_t pairs = count >> 1;
    ParallelFor(pairs, [&](uint32_t i) {
      auto a = PackedTraits<Tag>::load(n, i);
      PackedTraits<Tag>::store(d, i, f(a));
    });
    return;
  }
  ParallelFor(count, [&](uint32_t i) { Tag::set(d, i, f(Tag::get(n, i))); });
}

template <typename Tag>
__device__ __forceinline__ void CmpOp(VmCtx& ctx, uint32_t xd, uint32_t xn, uint32_t xm, uint32_t count, int type) {
  using S = typename Tag::S;
  if constexpr (Is16BitTag<Tag>::value) {
    switch (type) {
      case V_CMP_EQ:
        CmpOpPacked<Tag, V_CMP_EQ>(ctx, xd, xn, xm, count);
        return;
      case V_CMP_NE:
        CmpOpPacked<Tag, V_CMP_NE>(ctx, xd, xn, xm, count);
        return;
      case V_CMP_GT:
        CmpOpPacked<Tag, V_CMP_GT>(ctx, xd, xn, xm, count);
        return;
      case V_CMP_GE:
        CmpOpPacked<Tag, V_CMP_GE>(ctx, xd, xn, xm, count);
        return;
      case V_CMP_LT:
        CmpOpPacked<Tag, V_CMP_LT>(ctx, xd, xn, xm, count);
        return;
      case V_CMP_LE:
        CmpOpPacked<Tag, V_CMP_LE>(ctx, xd, xn, xm, count);
        return;
      default:
        CmpOpPacked<Tag, -1>(ctx, xd, xn, xm, count);
        return;
    }
  }
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  const S *m = UBCPtr<S>(ctx, xm);
  ParallelFor(count, [&](uint32_t i) {
    bool r = CompareValue(Tag::get(n, i), Tag::get(m, i), type);
    Tag::set(d, i, r ? 1 : 0);
  });
}

template <typename Tag>
__device__ __forceinline__ void CmpSOp(VmCtx& ctx, uint32_t xd, uint32_t xn, uint32_t count,
                                       typename Tag::scalar_t scalar, int type) {
  using S = typename Tag::S;
  if constexpr (Is16BitTag<Tag>::value) {
    switch (type) {
      case V_CMP_EQ:
        CmpSOpPacked<Tag, V_CMP_EQ>(ctx, xd, xn, count, scalar);
        return;
      case V_CMP_NE:
        CmpSOpPacked<Tag, V_CMP_NE>(ctx, xd, xn, count, scalar);
        return;
      case V_CMP_GT:
        CmpSOpPacked<Tag, V_CMP_GT>(ctx, xd, xn, count, scalar);
        return;
      case V_CMP_GE:
        CmpSOpPacked<Tag, V_CMP_GE>(ctx, xd, xn, count, scalar);
        return;
      case V_CMP_LT:
        CmpSOpPacked<Tag, V_CMP_LT>(ctx, xd, xn, count, scalar);
        return;
      case V_CMP_LE:
        CmpSOpPacked<Tag, V_CMP_LE>(ctx, xd, xn, count, scalar);
        return;
      default:
        CmpSOpPacked<Tag, -1>(ctx, xd, xn, count, scalar);
        return;
    }
  }
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  ParallelFor(count, [&](uint32_t i) {
    bool r = CompareValue(Tag::get(n, i), scalar, type);
    Tag::set(d, i, r ? 1 : 0);
  });
}

template <typename Tag>
__device__ __forceinline__ void SelectOp(VmCtx& ctx, uint32_t xd, uint32_t xn, uint32_t xm, uint32_t cond,
                                         uint32_t count) {
  using S = typename Tag::S;
  S *d = UBPtr<S>(ctx, xd);
  const S *n = UBCPtr<S>(ctx, xn);
  const S *m = UBCPtr<S>(ctx, xm);
  const S *c = UBCPtr<S>(ctx, cond);
  if constexpr (Is16BitTag<Tag>::value) {
    const uint32_t pairs = count >> 1;
    ParallelFor(pairs, [&](uint32_t i) {
      uint32_t cb = PackedTraits<Tag>::load_bits(c, i);
      uint32_t nb = PackedTraits<Tag>::load_bits(n, i);
      uint32_t mb = PackedTraits<Tag>::load_bits(m, i);
      uint32_t lo = ((cb & 0x00007fffu) != 0) ? (nb & 0xffffu) : (mb & 0xffffu);
      uint32_t hi = (((cb >> 16) & 0x00007fffu) != 0) ? ((nb >> 16) & 0xffffu) : ((mb >> 16) & 0xffffu);
      PackedTraits<Tag>::store_bits(d, i, lo | (hi << 16));
    });
    return;
  }
  ParallelFor(count, [&](uint32_t i) { d[i] = Tag::get(c, i) != 0 ? n[i] : m[i]; });
}

__device__ __forceinline__ void CopyBytesParallel(uint8_t *dst, const uint8_t *src, uint32_t bytes);

template <typename DstTag, typename SrcTag, typename Conv>
__device__ __forceinline__ void CastOp(VmCtx& ctx, uint32_t xd, uint32_t xn, uint32_t count, Conv conv) {
  using DS = typename DstTag::S;
  using SS = typename SrcTag::S;
  DS *d = UBPtr<DS>(ctx, xd);
  const SS *s = UBCPtr<SS>(ctx, xn);
  const uint32_t pairs = count >> 1;
  if constexpr (SameType<DstTag, F16Tag>::value && SameType<SrcTag, F32Tag>::value) {
    __half2 *dp = reinterpret_cast<__half2 *>(d);
    const float *sp = reinterpret_cast<const float *>(s);
    ParallelFor(pairs, [&](uint32_t i) { dp[i] = __floats2half2_rn(sp[2 * i], sp[2 * i + 1]); });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, F32Tag>::value && SameType<SrcTag, F16Tag>::value) {
    const __half2 *sp = reinterpret_cast<const __half2 *>(s);
    float *dp = reinterpret_cast<float *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      float2 v = __half22float2(sp[i]);
      dp[2 * i] = v.x;
      dp[2 * i + 1] = v.y;
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, BF16Tag>::value && SameType<SrcTag, F32Tag>::value) {
    uint32_t *dp = reinterpret_cast<uint32_t *>(d);
    const float *sp = reinterpret_cast<const float *>(s);
    ParallelFor(pairs, [&](uint32_t i) {
      uint32_t lo = static_cast<uint32_t>(F32ToBF16(sp[2 * i]));
      uint32_t hi = static_cast<uint32_t>(F32ToBF16(sp[2 * i + 1]));
      dp[i] = lo | (hi << 16);
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, F32Tag>::value && SameType<SrcTag, BF16Tag>::value) {
    const uint32_t *sp = reinterpret_cast<const uint32_t *>(s);
    float *dp = reinterpret_cast<float *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      uint32_t bits = sp[i];
      dp[2 * i] = BF16ToF32(static_cast<uint16_t>(bits));
      dp[2 * i + 1] = BF16ToF32(static_cast<uint16_t>(bits >> 16));
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, F16Tag>::value && SameType<SrcTag, I32Tag>::value) {
    const int2 *sp = reinterpret_cast<const int2 *>(s);
    uint32_t *dp = reinterpret_cast<uint32_t *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      int2 v = sp[i];
      uint32_t lo = static_cast<uint32_t>(F32ToF16(static_cast<float>(v.x)));
      uint32_t hi = static_cast<uint32_t>(F32ToF16(static_cast<float>(v.y)));
      dp[i] = lo | (hi << 16);
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, BoolTag>::value && SameType<SrcTag, F16Tag>::value) {
    const uint32_t *sp = reinterpret_cast<const uint32_t *>(s);
    uint16_t *dp = reinterpret_cast<uint16_t *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      uint32_t bits = sp[i];
      uint32_t lo = (bits & 0x7fffu) != 0 ? 1u : 0u;
      uint32_t hi = ((bits >> 16) & 0x7fffu) != 0 ? 1u : 0u;
      dp[i] = static_cast<uint16_t>(lo | (hi << 8));
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, I32Tag>::value && SameType<SrcTag, F16Tag>::value) {
    const uint32_t *sp = reinterpret_cast<const uint32_t *>(s);
    int2 *dp = reinterpret_cast<int2 *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      uint32_t bits = sp[i];
      int32_t lo = static_cast<int32_t>(F16ToF32(static_cast<uint16_t>(bits)));
      int32_t hi = static_cast<int32_t>(F16ToF32(static_cast<uint16_t>(bits >> 16)));
      dp[i] = make_int2(lo, hi);
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, I32Tag>::value && SameType<SrcTag, BF16Tag>::value) {
    const uint32_t *sp = reinterpret_cast<const uint32_t *>(s);
    int2 *dp = reinterpret_cast<int2 *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      uint32_t bits = sp[i];
      int32_t lo = static_cast<int32_t>(BF16ToF32(static_cast<uint16_t>(bits)));
      int32_t hi = static_cast<int32_t>(BF16ToF32(static_cast<uint16_t>(bits >> 16)));
      dp[i] = make_int2(lo, hi);
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, F16Tag>::value && SameType<SrcTag, BoolTag>::value) {
    const uint16_t *sp = reinterpret_cast<const uint16_t *>(s);
    uint32_t *dp = reinterpret_cast<uint32_t *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      uint16_t b = sp[i];
      uint32_t lo = (b & 0x00ffu) != 0 ? 0x3c00u : 0u;
      uint32_t hi = (b & 0xff00u) != 0 ? 0x3c00u : 0u;
      dp[i] = lo | (hi << 16);
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, I32Tag>::value && SameType<SrcTag, F32Tag>::value) {
    const float2 *sp = reinterpret_cast<const float2 *>(s);
    int2 *dp = reinterpret_cast<int2 *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      float2 v = sp[i];
      dp[i] = make_int2(static_cast<int32_t>(v.x), static_cast<int32_t>(v.y));
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  if constexpr (SameType<DstTag, F32Tag>::value && SameType<SrcTag, I32Tag>::value) {
    const int2 *sp = reinterpret_cast<const int2 *>(s);
    float2 *dp = reinterpret_cast<float2 *>(d);
    ParallelFor(pairs, [&](uint32_t i) {
      int2 v = sp[i];
      dp[i] = make_float2(static_cast<float>(v.x), static_cast<float>(v.y));
    });
    if ((count & 1u) != 0 && threadIdx.x == 0) {
      d[count - 1] = conv(s[count - 1]);
    }
    return;
  }
  ParallelFor(count, [&](uint32_t i) { d[i] = conv(s[i]); });
}

__device__ __forceinline__ void TrapUnsupported(uint32_t id, uint64_t head, const void *pc) {
  if (threadIdx.x == 0) {
    printf("DVM GPU: unsupported opcode %llu (head=0x%llx) at %p\n", static_cast<unsigned long long>(id),
           static_cast<unsigned long long>(head), pc);
  }
  __trap();
}

__device__ __forceinline__ void CopyBytesSerial(uint8_t *dst, const uint8_t *src, uint32_t bytes) {
  uint32_t off = 0;
  uint32_t align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src));
  if ((align & 15u) == 0) {
    for (; off + 16 <= bytes; off += 16) {
      *reinterpret_cast<uint4 *>(dst + off) = *reinterpret_cast<const uint4 *>(src + off);
    }
  } else if ((align & 7u) == 0) {
    for (; off + 8 <= bytes; off += 8) {
      *reinterpret_cast<uint64_t *>(dst + off) = *reinterpret_cast<const uint64_t *>(src + off);
    }
  } else if ((align & 3u) == 0) {
    for (; off + 4 <= bytes; off += 4) {
      *reinterpret_cast<uint32_t *>(dst + off) = *reinterpret_cast<const uint32_t *>(src + off);
    }
  }
  for (; off < bytes; ++off) {
    dst[off] = src[off];
  }
}

__device__ __forceinline__ void CopyBytesParallel(uint8_t *dst, const uint8_t *src, uint32_t bytes) {
  if (bytes == 0) {
    return;
  }
  uint32_t off = 0;
  uint32_t align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src));
  if ((align & 15u) == 0) {
    uint32_t count = bytes >> 4;
    ParallelFor(count, [&](uint32_t i) {
      *reinterpret_cast<uint4 *>(dst + (i << 4)) = *reinterpret_cast<const uint4 *>(src + (i << 4));
    });
    off = count << 4;
  } else if ((align & 7u) == 0) {
    uint32_t count = bytes >> 3;
    ParallelFor(count, [&](uint32_t i) {
      *reinterpret_cast<uint64_t *>(dst + (i << 3)) = *reinterpret_cast<const uint64_t *>(src + (i << 3));
    });
    off = count << 3;
  } else if ((align & 3u) == 0) {
    uint32_t count = bytes >> 2;
    ParallelFor(count, [&](uint32_t i) {
      *reinterpret_cast<uint32_t *>(dst + (i << 2)) = *reinterpret_cast<const uint32_t *>(src + (i << 2));
    });
    off = count << 2;
  }
  ParallelFor(bytes - off, [&](uint32_t i) { dst[off + i] = src[off + i]; });
}

__device__ __forceinline__ void ZeroBytesSerial(uint8_t *dst, uint32_t bytes) {
  uint32_t off = 0;
  uint32_t align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst));
  if ((align & 15u) == 0) {
    for (; off + 16 <= bytes; off += 16) {
      *reinterpret_cast<uint4 *>(dst + off) = make_uint4(0, 0, 0, 0);
    }
  } else if ((align & 7u) == 0) {
    for (; off + 8 <= bytes; off += 8) {
      *reinterpret_cast<uint64_t *>(dst + off) = 0;
    }
  } else if ((align & 3u) == 0) {
    for (; off + 4 <= bytes; off += 4) {
      *reinterpret_cast<uint32_t *>(dst + off) = 0;
    }
  }
  for (; off < bytes; ++off) {
    dst[off] = 0;
  }
}

__device__ __forceinline__ void ZeroBytesParallel(uint8_t *dst, uint32_t bytes) {
  if (bytes == 0) {
    return;
  }
  uint32_t off = 0;
  uint32_t align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst));
  if ((align & 15u) == 0) {
    uint32_t count = bytes >> 4;
    ParallelFor(count, [&](uint32_t i) { *reinterpret_cast<uint4 *>(dst + (i << 4)) = make_uint4(0, 0, 0, 0); });
    off = count << 4;
  } else if ((align & 7u) == 0) {
    uint32_t count = bytes >> 3;
    ParallelFor(count, [&](uint32_t i) { *reinterpret_cast<uint64_t *>(dst + (i << 3)) = 0; });
    off = count << 3;
  } else if ((align & 3u) == 0) {
    uint32_t count = bytes >> 2;
    ParallelFor(count, [&](uint32_t i) { *reinterpret_cast<uint32_t *>(dst + (i << 2)) = 0; });
    off = count << 2;
  }
  ParallelFor(bytes - off, [&](uint32_t i) { dst[off + i] = 0; });
}

__device__ __forceinline__ void CopyRows(uint8_t *dst, const uint8_t *src, uint32_t n, uint32_t len,
                                         uint32_t src_stride, uint32_t dst_stride) {
  if (n == 0 || len == 0) {
    return;
  }
  if (n == 1 || (src_stride == len && dst_stride == len)) {
    CopyBytesParallel(dst, src, n * len);
    return;
  }
  if (n >= blockDim.x && len <= 16 * blockDim.x) {
    ParallelFor(n, [&](uint32_t row) {
      CopyBytesSerial(dst + row * dst_stride, src + row * src_stride, len);
    });
    return;
  }
  for (uint32_t row = 0; row < n; ++row) {
    CopyBytesParallel(dst + row * dst_stride, src + row * src_stride, len);
  }
}

__device__ __forceinline__ void ZeroRows(uint8_t *dst, uint32_t n, uint32_t len, uint32_t dst_stride) {
  if (n == 0 || len == 0) {
    return;
  }
  if (n == 1 || dst_stride == len) {
    ZeroBytesParallel(dst, n * len);
    return;
  }
  if (n >= blockDim.x && len <= 16 * blockDim.x) {
    ParallelFor(n, [&](uint32_t row) { ZeroBytesSerial(dst + row * dst_stride, len); });
    return;
  }
  for (uint32_t row = 0; row < n; ++row) {
    ZeroBytesParallel(dst + row * dst_stride, len);
  }
}

__device__ __forceinline__ void CopyGmToUb(VmCtx &ctx, uint32_t xd, const uint8_t *src, uint32_t n, uint32_t len,
                                           uint32_t src_gap, uint32_t dst_gap32) {
  if (n == 0 || len == 0) {
    return;
  }
  uint8_t *dst = ctx.ub + xd;
  uint32_t dst_row = AlignUp32(len) + (dst_gap32 << 5);
  uint32_t align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src));
  if (n == 1 && (align & 15u) == 0) {
    uint32_t count = len >> 4;
    ParallelFor(count, [&](uint32_t i) {
      uint4 v = __ldg(reinterpret_cast<const uint4 *>(src + (i << 4)));
      *reinterpret_cast<uint4 *>(dst + (i << 4)) = v;
    });
    uint32_t off = count << 4;
    if (off < len) {
      CopyBytesSerial(dst + off, src + off, len - off);
    }
  } else {
    CopyRows(dst, src, n, len, len + src_gap, dst_row);
  }
  uint32_t pad = AlignUp32(len) - len;
  if (pad != 0) {
    ZeroRows(dst + len, n, pad, dst_row);
  }
}

__device__ __forceinline__ void CopyUbToGm(VmCtx &ctx, uint8_t *dst, uint32_t xn, uint32_t n, uint32_t len,
                                           uint32_t src_gap32, uint32_t dst_gap) {
  if (n == 0 || len == 0) {
    return;
  }
  const uint8_t *src = ctx.ub + xn;
  uint32_t src_row = AlignUp32(len) + (src_gap32 << 5);
  uint32_t dst_row = len + dst_gap;
  CopyRows(dst, src, n, len, src_row, dst_row);
}

template <typename T>
struct BroadcastPack {
  static constexpr uint32_t kElems = sizeof(T) == 1 ? 4u : (sizeof(T) == 2 ? 2u : 1u);
  static constexpr bool kPacked = kElems > 1;
  __device__ __forceinline__ static uint32_t splat(T value) {
    if constexpr (sizeof(T) == 1) {
      return static_cast<uint32_t>(value) * 0x01010101u;
    } else if constexpr (sizeof(T) == 2) {
      uint32_t bits = static_cast<uint32_t>(value);
      return bits | (bits << 16);
    } else {
      return static_cast<uint32_t>(value);
    }
  }
};

template <typename T>
__device__ __forceinline__ void BroadcastFillParallel(T *dst, uint32_t count, T value) {
  if constexpr (BroadcastPack<T>::kPacked) {
    constexpr uint32_t kElems = BroadcastPack<T>::kElems;
    if ((count % kElems) == 0 && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0 && count / kElems >= blockDim.x) {
      uint32_t *dp = reinterpret_cast<uint32_t *>(dst);
      uint32_t word = BroadcastPack<T>::splat(value);
      ParallelFor(count / kElems, [&](uint32_t i) { dp[i] = word; });
      return;
    }
  }
  ParallelFor(count, [&](uint32_t i) { dst[i] = value; });
}

template <typename T>
__device__ __forceinline__ void BroadcastFillSerial(T *dst, uint32_t count, T value) {
  if constexpr (BroadcastPack<T>::kPacked) {
    constexpr uint32_t kElems = BroadcastPack<T>::kElems;
    if ((count % kElems) == 0 && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
      uint32_t *dp = reinterpret_cast<uint32_t *>(dst);
      uint32_t word = BroadcastPack<T>::splat(value);
      uint32_t words = count / kElems;
      for (uint32_t i = 0; i < words; ++i) {
        dp[i] = word;
      }
      return;
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    dst[i] = value;
  }
}

template <typename T>
__device__ __forceinline__ void BroadcastS(VmCtx &ctx, uint32_t xd, uint32_t count, T scalar) {
  T *d = UBPtr<T>(ctx, xd);
  BroadcastFillParallel(d, count, scalar);
}

template <typename T>
__device__ __forceinline__ void BroadcastX(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t count,
                                           uint32_t lead_num, uint32_t iter_num, uint32_t lead_pad) {
  T *d = UBPtr<T>(ctx, xd);
  const T *s = UBCPtr<T>(ctx, xn);
  uint32_t src_stride = lead_num + lead_pad;
  uint32_t dst_elems = iter_num * lead_num * count;
  if (dst_elems == 0) {
    return;
  }
  uint32_t groups = iter_num * lead_num;
  if (count >= blockDim.x) {
    if constexpr (BroadcastPack<T>::kPacked) {
      constexpr uint32_t kElems = BroadcastPack<T>::kElems;
      if ((count % kElems) == 0 && (reinterpret_cast<uintptr_t>(d) & 3u) == 0 && count / kElems >= blockDim.x) {
        for (uint32_t i = 0; i < iter_num; ++i) {
          const T *src_row = s + i * src_stride;
          T *dst_row = d + i * lead_num * count;
          for (uint32_t j = 0; j < lead_num; ++j) {
            uint32_t *dp = reinterpret_cast<uint32_t *>(dst_row + j * count);
            uint32_t word = BroadcastPack<T>::splat(src_row[j]);
            ParallelFor(count / kElems, [&](uint32_t k) { dp[k] = word; });
          }
        }
        return;
      }
    }
    for (uint32_t i = 0; i < iter_num; ++i) {
      const T *src_row = s + i * src_stride;
      T *dst_row = d + i * lead_num * count;
      for (uint32_t j = 0; j < lead_num; ++j) {
        T *dst = dst_row + j * count;
        T value = src_row[j];
        ParallelFor(count, [&](uint32_t k) { dst[k] = value; });
      }
    }
  } else if (groups >= blockDim.x) {
    ParallelFor(groups, [&](uint32_t g) {
      uint32_t i = g / lead_num;
      uint32_t j = g - i * lead_num;
      BroadcastFillSerial(d + (i * lead_num + j) * count, count, s[i * src_stride + j]);
    });
  } else {
    uint32_t row = lead_num * count;
    if constexpr (BroadcastPack<T>::kPacked) {
      constexpr uint32_t kElems = BroadcastPack<T>::kElems;
      if ((count % kElems) == 0 && (reinterpret_cast<uintptr_t>(d) & 3u) == 0 &&
          dst_elems / kElems >= blockDim.x) {
        uint32_t *dp = reinterpret_cast<uint32_t *>(d);
        ParallelFor(dst_elems / kElems, [&](uint32_t t) {
          uint32_t idx = t * kElems;
          uint32_t i = idx / row;
          uint32_t rem = idx - i * row;
          uint32_t j = rem / count;
          dp[t] = BroadcastPack<T>::splat(s[i * src_stride + j]);
        });
        return;
      }
    }
    ParallelFor(dst_elems, [&](uint32_t idx) {
      uint32_t i = idx / row;
      uint32_t rem = idx - i * row;
      uint32_t j = rem / count;
      d[idx] = s[i * src_stride + j];
    });
  }
}

__device__ __forceinline__ void BroadcastY(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t iter_num,
                                           uint32_t dup_num, uint32_t dup_stride) {
  uint32_t block = dup_stride * 32;
  uint32_t dst_bytes = iter_num * dup_num * block;
  if (dst_bytes == 0) {
    return;
  }
  uint8_t *d = ctx.ub + xd;
  const uint8_t *s = ctx.ub + xn;
  uint32_t per_iter = dup_num * block;
  uint32_t groups = iter_num * dup_num;
  if (block >= blockDim.x) {
    for (uint32_t i = 0; i < iter_num; ++i) {
      const uint8_t *src_row = s + i * block;
      uint8_t *dst_row = d + i * per_iter;
      for (uint32_t j = 0; j < dup_num; ++j) {
        CopyBytesParallel(dst_row + j * block, src_row, block);
      }
    }
  } else if (groups >= blockDim.x) {
    ParallelFor(groups, [&](uint32_t g) {
      uint32_t i = g / dup_num;
      uint32_t j = g - i * dup_num;
      CopyBytesSerial(d + i * per_iter + j * block, s + i * block, block);
    });
  } else {
    for (uint32_t i = 0; i < iter_num; ++i) {
      const uint8_t *src_row = s + i * block;
      uint8_t *dst_row = d + i * per_iter;
      for (uint32_t j = 0; j < dup_num; ++j) {
        CopyBytesParallel(dst_row + j * block, src_row, block);
      }
    }
  }
}

__device__ __forceinline__ void CopyOp(VmCtx &ctx, uint32_t xd, uint32_t xn, uint32_t lenburst) {
  uint32_t bytes = lenburst * 32;
  if (bytes == 0) {
    return;
  }
  uint8_t *d = ctx.ub + xd;
  uint8_t *s = ctx.ub + xn;
  CopyBytesParallel(d, s, bytes);
}

__device__ __forceinline__ void LoadOp(VmCtx &ctx, uint64_t *pc, uint64_t head, uint32_t tile_idx, bool is_last) {
  vLoad op;
  vLoad::Decode(pc, head, op);
  const uint8_t *from = reinterpret_cast<const uint8_t *>(op.from);
  uint32_t round_rank = NarrowU32(op.round_rank);
  uint32_t body_iter = NarrowU32(op.body_iter);
  uint32_t iter_size = NarrowU32(op.iter_size);
  uint32_t tail_iter = NarrowU32(op.tail_iter);
  uint32_t tile_stride = NarrowU32(op.tile_stride);
  uint32_t xn = NarrowU32(op.xn);
  uint32_t pad_size = NarrowU32(op.pad_size);
  if (round_rank > 0) {
    tile_idx = RoundUpTileIdxGpu<kGpuRoundCacheLoad>(tile_idx, round_rank, pc + vLoad::ROUND_OFFSET);
  }
  if (is_last) {
    if (body_iter == 1) {
      iter_size = tail_iter;
    } else {
      body_iter = tail_iter;
    }
  }
  uint64_t tile_off = static_cast<uint64_t>(tile_stride) * tile_idx;
  const uint8_t *src = from + tile_off;
  CopyGmToUb(ctx, xn, src, body_iter, iter_size, 0, pad_size >> 5);
}

__device__ __forceinline__ void ViewLoopOffsets(const uint64_t *loops, uint32_t outer, uint64_t &src_off,
                                               uint64_t &dst_off) {
  for (uint32_t i = 0; outer != 0; ++i) {
    uint64_t size, ds, ss;
    vViewLoad::DecodeLoop(loops[i], size, ds, ss);
    uint64_t coord = outer % size;
    src_off += coord * ss;
    dst_off += coord * ds;
    outer /= size;
  }
}

template <typename T>
__device__ __forceinline__ void LoadViewXCopyTyped(VmCtx &ctx, const vViewLoadX &op, const uint8_t *src,
                                                   const uint64_t *loops, uint32_t width, uint32_t count) {
  constexpr uint32_t kBytes = sizeof(T);
  uint8_t *dst_base = UBPtr<uint8_t>(ctx, NarrowU32(op.xd));
  const uint64_t iter_stride = op.iter_stride;
  ParallelFor(count, [&](uint32_t index) {
    uint32_t outer = index / width;
    uint32_t column = index - outer * width;
    uint64_t src_off = static_cast<uint64_t>(column) * iter_stride;
    uint64_t dst_off = static_cast<uint64_t>(column) * kBytes;
    ViewLoopOffsets(loops, outer, src_off, dst_off);
    const uint8_t *in = src + src_off;
    uint8_t *out = dst_base + dst_off;
    if constexpr (kBytes == 1) {
      *out = *in;
    } else if (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & (kBytes - 1u)) == 0) {
      *reinterpret_cast<T *>(out) = *reinterpret_cast<const T *>(in);
    } else {
      for (uint32_t b = 0; b < kBytes; ++b) {
        out[b] = in[b];
      }
    }
  });
}

template <typename T>
__device__ __forceinline__ void LoadViewXCopyOne(const uint8_t *in, uint8_t *out) {
  constexpr uint32_t kBytes = sizeof(T);
  if constexpr (kBytes == 1) {
    *out = *in;
  } else if (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & (kBytes - 1u)) == 0) {
    *reinterpret_cast<T *>(out) = *reinterpret_cast<const T *>(in);
  } else {
    for (uint32_t b = 0; b < kBytes; ++b) {
      out[b] = in[b];
    }
  }
}

template <typename T, uint32_t kElems>
__device__ __forceinline__ void LoadViewXCopyPacked(VmCtx &ctx, const vViewLoadX &op, const uint8_t *src,
                                                    const uint64_t *loops, uint32_t width, uint32_t count) {
  if (count == 0 || width == 0) {
    return;
  }
  constexpr uint32_t kBytes = sizeof(T);
  uint8_t *dst_base = UBPtr<uint8_t>(ctx, NarrowU32(op.xd));
  const uint64_t iter_stride = op.iter_stride;
  const uint32_t rows = count / width;
  const uint32_t groups_per_row = width / kElems;
  const uint32_t tail = width - groups_per_row * kElems;
  if (groups_per_row != 0) {
    ParallelFor(rows * groups_per_row, [&](uint32_t g) {
      uint32_t row = g / groups_per_row;
      uint32_t p = g - row * groups_per_row;
      uint32_t column = p * kElems;
      uint64_t src_off = static_cast<uint64_t>(column) * iter_stride;
      uint64_t dst_off = static_cast<uint64_t>(column) * kBytes;
      ViewLoopOffsets(loops, row, src_off, dst_off);
      const uint8_t *in = src + src_off;
      uint8_t *out = dst_base + dst_off;
      if ((reinterpret_cast<uintptr_t>(out) & 3u) == 0 && (reinterpret_cast<uintptr_t>(in) & 3u) == 0 &&
          iter_stride == kBytes) {
        *reinterpret_cast<uint32_t *>(out) = *reinterpret_cast<const uint32_t *>(in);
        return;
      }
      bool packed_ok = (reinterpret_cast<uintptr_t>(out) & 3u) == 0;
      uint32_t packed = 0;
      if (packed_ok) {
        if constexpr (kBytes == 1) {
          for (uint32_t e = 0; e < kElems; ++e) {
            packed |= static_cast<uint32_t>(in[e * iter_stride]) << (8u * e);
          }
        } else {
          for (uint32_t e = 0; e < kElems; ++e) {
            const uint8_t *pe = in + static_cast<uint64_t>(e) * iter_stride;
            if ((reinterpret_cast<uintptr_t>(pe) & 1u) != 0) {
              packed_ok = false;
              break;
            }
            packed |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(pe)) << (16u * e);
          }
        }
      }
      if (packed_ok) {
        *reinterpret_cast<uint32_t *>(out) = packed;
      } else {
        for (uint32_t e = 0; e < kElems; ++e) {
          const uint8_t *pe = in + static_cast<uint64_t>(e) * iter_stride;
          LoadViewXCopyOne<T>(pe, out + e * kBytes);
        }
      }
    });
  }
  if (tail != 0) {
    ParallelFor(rows * tail, [&](uint32_t t) {
      uint32_t row = t / tail;
      uint32_t e = t - row * tail;
      uint32_t column = groups_per_row * kElems + e;
      uint64_t src_off = static_cast<uint64_t>(column) * iter_stride;
      uint64_t dst_off = static_cast<uint64_t>(column) * kBytes;
      ViewLoopOffsets(loops, row, src_off, dst_off);
      LoadViewXCopyOne<T>(src + src_off, dst_base + dst_off);
    });
  }
}

__device__ void LoadViewXCopyGeneric(VmCtx &ctx, const vViewLoadX &op, const uint8_t *src, const uint64_t *loops,
                                     uint32_t width, uint32_t count) {
  uint8_t *dst_base = UBPtr<uint8_t>(ctx, NarrowU32(op.xd));
  const uint64_t type_size = op.type_size;
  const uint64_t iter_stride = op.iter_stride;
  ParallelFor(count, [&](uint32_t index) {
    uint32_t outer = index / width;
    uint32_t column = index - outer * width;
    uint64_t src_off = static_cast<uint64_t>(column) * iter_stride;
    uint64_t dst_off = static_cast<uint64_t>(column) * type_size;
    ViewLoopOffsets(loops, outer, src_off, dst_off);
    const uint8_t *in = src + src_off;
    uint8_t *out = dst_base + dst_off;
    for (uint32_t b = 0; b < type_size; ++b) {
      out[b] = in[b];
    }
  });
}

__device__ void LoadViewX(VmCtx &ctx, uint64_t *pc, uint64_t head, uint32_t tile_idx, bool is_last) {
  vViewLoadX op;
  vViewLoadX::Decode(pc, head, op);
  auto src = reinterpret_cast<const uint8_t *>(op.from) + op.offset;
  const auto loops = pc + vViewLoadX::VAR_OFFSET;
  for (auto i = op.tile_depth; i > 0; --i) {
    uint64_t space, stride;
    vViewLoad::DecodeTile(loops[op.loop_depth + i - 1], space, stride);
    src += (tile_idx / space) * stride;
    tile_idx %= space;
  }
  auto width = static_cast<uint32_t>(is_last && !op.loop_depth ? op.tail_size : op.iter_size);
  uint32_t count = width;
  for (uint32_t i = 0; i < op.loop_depth; ++i) {
    uint64_t size, ds, ss;
    vViewLoad::DecodeLoop(loops[i], size, ds, ss);
    count *= is_last && i + 1 == op.loop_depth ? op.tail_size : size;
  }
  switch (NarrowU32(op.type_size)) {
    case 1:
      LoadViewXCopyPacked<uint8_t, 4>(ctx, op, src, loops, width, count);
      break;
    case 2:
      LoadViewXCopyPacked<uint16_t, 2>(ctx, op, src, loops, width, count);
      break;
    case 4:
      LoadViewXCopyTyped<uint32_t>(ctx, op, src, loops, width, count);
      break;
    case 8:
      LoadViewXCopyTyped<uint64_t>(ctx, op, src, loops, width, count);
      break;
    default:
      LoadViewXCopyGeneric(ctx, op, src, loops, width, count);
      break;
  }
}

__device__ __forceinline__ void StoreOp(VmCtx &ctx, uint64_t *pc, uint64_t head, uint32_t tile_idx, bool is_last) {
  vStore op;
  vStore::Decode(pc, head, op);
  uint8_t *to = reinterpret_cast<uint8_t *>(op.to);
  uint32_t round_rank = NarrowU32(op.round_rank);
  uint32_t iter_num = NarrowU32(op.iter_num);
  uint32_t iter_size = NarrowU32(op.iter_size);
  uint32_t iter_tail = NarrowU32(op.iter_tail);
  uint32_t tile_stride = NarrowU32(op.tile_stride);
  uint32_t xn = NarrowU32(op.xn);
  uint32_t pad_size = NarrowU32(op.pad_size);
  if (round_rank > 0) {
    tile_idx = RoundUpTileIdxGpu<kGpuRoundCacheStore>(tile_idx, round_rank, pc + vStore::ROUND_OFFSET);
    if (tile_idx == kInvalidTile) {
      return;
    }
  }
  if (is_last) {
    if (iter_num == 1) {
      iter_size = iter_tail;
    } else {
      iter_num = iter_tail;
    }
  }
  uint64_t tile_off = static_cast<uint64_t>(tile_stride) * tile_idx;
  uint8_t *dst = to + tile_off;
  CopyUbToGm(ctx, dst, xn, iter_num, iter_size, pad_size >> 5, 0);
}

__device__ __forceinline__ void ClearPadOp(VmCtx &ctx, uint64_t *pc, uint64_t head, bool is_last) {
  vClearPad op;
  vClearPad::Decode(pc, head, op);
  uint32_t iter_num = NarrowU32(op.iter_num);
  uint32_t iter_size = NarrowU32(op.iter_size);
  uint32_t iter_stride = NarrowU32(op.iter_stride);
  uint32_t simd_width = NarrowU32(op.simd_width);
  uint32_t iter_tail = NarrowU32(op.iter_tail);
  if (is_last && iter_tail != 0) {
    iter_size = iter_tail;
    iter_stride = iter_tail + simd_width - (iter_tail % simd_width);
  }
  if (iter_num == 0 || iter_size >= iter_stride) {
    return;
  }
  union {
    uint32_t u;
    float f;
  } scalar;
  scalar.u = static_cast<uint32_t>(op.scalar);
  float *xd = UBPtr<float>(ctx, NarrowU32(op.xd));
  uint32_t pad = iter_stride - iter_size;
  ParallelFor(iter_num * pad, [&](uint32_t idx) {
    uint32_t row = idx / pad;
    uint32_t col = idx - row * pad;
    xd[row * iter_stride + iter_size + col] = scalar.f;
  });
}

__device__ __noinline__ void ReduceSumXSmall(VmCtx &ctx, const vReduceX &op, uint32_t red_size,
                                             uint32_t dup_block, uint32_t dst_stride, uint32_t src_stride,
                                             uint32_t group_count) {
  float *xd = UBPtr<float>(ctx, NarrowU32(op.xd));
  const float *xn = UBCPtr<float>(ctx, NarrowU32(op.xn));
  if (red_size == 1) {
    ParallelFor(group_count, [&](uint32_t idx) {
      uint32_t k = idx / dup_block;
      uint32_t i = idx - k * dup_block;
      xd[k * dst_stride + i] = xn[k * src_stride + i];
    });
    return;
  }
  const bool rotate = red_size >= 8 && (red_size & (red_size - 1u)) == 0;
  if (!rotate) {
    ParallelFor(group_count, [&](uint32_t idx) {
      uint32_t k = idx / dup_block;
      uint32_t i = idx - k * dup_block;
      const float *src = xn + k * src_stride + i * red_size;
      double sum = 0.0;
      for (uint32_t j = 0; j < red_size; ++j) {
        sum += static_cast<double>(src[j]);
      }
      xd[k * dst_stride + i] = static_cast<float>(sum);
    });
    return;
  }
  const uint32_t mask = red_size - 1u;
  ParallelFor(group_count, [&](uint32_t idx) {
    uint32_t k = idx / dup_block;
    uint32_t i = idx - k * dup_block;
    const float *src = xn + k * src_stride + i * red_size;
    const uint32_t start = idx & mask;
    double sum = 0.0;
    for (uint32_t t = 0; t < red_size; ++t) {
      sum += static_cast<double>(src[(start + t) & mask]);
    }
    xd[k * dst_stride + i] = static_cast<float>(sum);
  });
}

__device__ __forceinline__ void ReduceSumXOp(VmCtx &ctx, uint64_t *pc, uint64_t head, bool is_last) {
  vReduceX op;
  vReduceX::Decode(pc, head, op);
  vReduceX::DecodeBlock(pc, op);
  uint32_t red_size = NarrowU32(is_last ? op.red_tail : op.red_size);
  uint32_t dup_size = NarrowU32(op.dup_size);
  uint32_t dup_block = NarrowU32(op.dup_block);
  uint32_t dup_pad = NarrowU32(op.dup_pad);
  if (red_size == 0 || dup_size == 0 || dup_block == 0) {
    return;
  }
  float *xd = UBPtr<float>(ctx, NarrowU32(op.xd));
  const float *xn = UBCPtr<float>(ctx, NarrowU32(op.xn));
  uint32_t dst_stride = dup_block + dup_pad;
  uint32_t src_stride = red_size * dup_block;
  uint32_t iter_count = dup_size / dup_block;
  uint32_t group_count = iter_count * dup_block;
  if (red_size < 64) {
    ReduceSumXSmall(ctx, op, red_size, dup_block, dst_stride, src_stride, group_count);
    return;
  }
  if (group_count == 1) {
    double sum = 0.0;
    for (uint32_t j = threadIdx.x; j < red_size; j += blockDim.x) {
      sum += static_cast<double>(xn[j]);
    }
    sum = BlockReduceSum(sum, reinterpret_cast<double *>(xd + 2));
    if (threadIdx.x == 0) {
      xd[0] = static_cast<float>(sum);
    }
    __syncthreads();
    return;
  }
  uint32_t warp_count = (blockDim.x + 31u) >> 5;
  uint32_t warp = threadIdx.x >> 5;
  uint32_t lane = threadIdx.x & 31u;
  for (uint32_t idx = warp; idx < group_count; idx += warp_count) {
    uint32_t k = idx / dup_block;
    uint32_t i = idx - k * dup_block;
    const float *src = xn + k * src_stride + i * red_size;
    double sum = 0.0;
    for (uint32_t j = lane; j < red_size; j += 32u) {
      sum += static_cast<double>(src[j]);
    }
    sum = WarpReduceSum(sum);
    if (lane == 0) {
      xd[k * dst_stride + i] = static_cast<float>(sum);
    }
  }
}

__device__ __forceinline__ void ReduceSumYOp(VmCtx &ctx, uint64_t *pc, uint64_t head, bool is_last) {
  vReduceY op;
  vReduceY::Decode(pc, head, op);
  uint32_t red_size = NarrowU32(is_last ? op.red_tail : op.red_size);
  uint32_t iter_size = NarrowU32(op.iter_size);
  uint32_t dup_num = NarrowU32(op.dup_num);
  if (red_size == 0 || iter_size == 0 || dup_num == 0) {
    return;
  }
  float *xd = UBPtr<float>(ctx, NarrowU32(op.xd));
  const float *xn = UBCPtr<float>(ctx, NarrowU32(op.xn));
  uint32_t count = dup_num * iter_size;
  if (red_size == 1) {
    ParallelFor(count, [&](uint32_t idx) { xd[idx] = xn[idx]; });
    return;
  }
  uint32_t src_stride = red_size * iter_size;
  ParallelFor(count, [&](uint32_t idx) {
    uint32_t d = idx / iter_size;
    uint32_t t = idx - d * iter_size;
    const float *src = xn + d * src_stride + t;
    double sum = 0.0;
    for (uint32_t k = 0; k < red_size; ++k) {
      sum += static_cast<double>(src[k * iter_size]);
    }
    xd[idx] = static_cast<float>(sum);
  });
}

__device__ __forceinline__ bool AtomicCumInRound(uint32_t tile_idx, uint32_t round_rank, const uint64_t *rounds,
                                                 bool is_begin) {
  if (round_rank == 1) {
    uint32_t r1 = static_cast<uint32_t>(rounds[0]);
    return (tile_idx % r1) == 0 || is_begin;
  }
  if (round_rank == 3) {
    uint32_t r2 = static_cast<uint32_t>(rounds[0] >> 32);
    uint32_t r3 = static_cast<uint32_t>(rounds[1]);
    uint32_t p2 = tile_idx % (r2 * r3);
    uint32_t p3 = p2 / r3;
    return p3 * r3 == p2 || is_begin;
  }
  return true;
}

__device__ __forceinline__ void AtomicCumOp(VmCtx &ctx, uint64_t *pc, uint64_t head, uint32_t tile_idx,
                                            bool is_begin) {
  vAtomicCum op;
  vAtomicCum::Decode(pc, head, op);
  uint32_t count = NarrowU32(op.count);
  if (count == 0) {
    return;
  }
  float *xd = UBPtr<float>(ctx, NarrowU32(op.xd));
  const float *xn = UBCPtr<float>(ctx, NarrowU32(op.xn));
  uint32_t round_rank = NarrowU32(op.round_rank);
  if (round_rank != 0 && !AtomicCumInRound(tile_idx, round_rank, pc + vAtomicCum::ROUND_OFFSET, is_begin)) {
    ParallelFor(count, [&](uint32_t i) { xd[i] += xn[i]; });
  } else {
    ParallelFor(count, [&](uint32_t i) { xd[i] = xn[i]; });
  }
}

__device__ __forceinline__ void StoreAtomicOp(VmCtx &ctx, uint64_t *pc, uint64_t head, uint32_t tile_idx, bool is_end,
                                              bool is_last) {
  vStoreAtomic op;
  vStoreAtomic::Decode(pc, head, op);
  uint32_t round_rank = NarrowU32(op.round_rank);
  if (round_rank != 0) {
    uint32_t mapped = RoundUpTileIdxGpu<kGpuRoundStoreAtomic>(tile_idx, round_rank, pc + vStoreAtomic::ROUND_OFFSET);
    if (mapped == kInvalidTile) {
      if (!is_end) {
        return;
      }
      mapped = RoundUpTileIdxGpu<kGpuRoundCacheNone>(tile_idx, round_rank, pc + vStoreAtomic::ROUND_OFFSET);
    }
    tile_idx = mapped;
  }
  if (op.red_op != V_RED_SUM) {
    return;
  }
  if (is_last) {
    op.iter_num = op.iter_tail;
  }
  uint32_t iter_num = NarrowU32(op.iter_num);
  uint32_t iter_size = NarrowU32(op.iter_size);
  uint32_t pad_size = NarrowU32(op.pad_size);
  if (iter_num == 0 || iter_size < sizeof(float)) {
    return;
  }
  uint32_t elem_count = iter_size / sizeof(float);
  uint32_t src_row = iter_size + pad_size;
  const uint8_t *src = ctx.ub + NarrowU32(op.xn);
  uint8_t *dst = reinterpret_cast<uint8_t *>(op.to) + static_cast<uint64_t>(tile_idx) * op.tile_stride;
  ParallelFor(iter_num * elem_count, [&](uint32_t idx) {
    uint32_t row = idx / elem_count;
    uint32_t col = idx - row * elem_count;
    float value = reinterpret_cast<const float *>(src + row * src_row)[col];
    atomicAdd(reinterpret_cast<float *>(dst + row * iter_size) + col, value);
  });
}

__device__ __forceinline__ void RunOp(VmCtx &ctx, uint64_t *pc, uint64_t head, uint32_t tile_idx, bool is_begin,
                                      bool is_end, bool is_last) {
  uint32_t id = head >> V_HEAD_ID_OFFSET;
  switch (id) {
    case F_LOAD:
      LoadOp(ctx, pc, head, tile_idx, is_last);
      break;
    case F_LOAD_VIEW_X:
      LoadViewX(ctx, pc, head, tile_idx, is_last);
      break;
    case F_STORE:
      StoreOp(ctx, pc, head, tile_idx, is_last);
      break;
    case F_STORE_ATOMIC:
      StoreAtomicOp(ctx, pc, head, tile_idx, is_end, is_last);
      break;
    case F_LOAD_DUMMY:
      break;
    case F_NOP:
      break;
    case F_COPY: {
      vCopy op;
      vCopy::Decode(pc, head, op);
      CopyOp(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.lenburst));
      break;
    }
    case F_BROADCAST_S: {
      vBroadcastS op;
      vBroadcastS::Decode(pc, head, op);
      BroadcastS<uint32_t>(ctx, NarrowU32(op.xd), NarrowU32(op.count), static_cast<uint32_t>(op.scalar));
      break;
    }
    case F_BROADCAST_S_B8: {
      vBroadcastS op;
      vBroadcastS::Decode(pc, head, op);
      BroadcastS<uint8_t>(ctx, NarrowU32(op.xd), NarrowU32(op.count), static_cast<uint8_t>(op.scalar));
      break;
    }
    case F_BROADCAST_S_B16: {
      vBroadcastS op;
      vBroadcastS::Decode(pc, head, op);
      BroadcastS<uint16_t>(ctx, NarrowU32(op.xd), NarrowU32(op.count), static_cast<uint16_t>(op.scalar));
      break;
    }
    case F_BROADCAST_X_B8: {
      vBroadcastX op;
      vBroadcastX::Decode(pc, head, op);
      BroadcastX<uint8_t>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count),
                          NarrowU32(op.lead_num), NarrowU32(op.iter_num), NarrowU32(op.lead_pad));
      break;
    }
    case F_BROADCAST_X_B16: {
      vBroadcastX op;
      vBroadcastX::Decode(pc, head, op);
      BroadcastX<uint16_t>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count),
                           NarrowU32(op.lead_num), NarrowU32(op.iter_num), NarrowU32(op.lead_pad));
      break;
    }
    case F_BROADCAST_X_B32: {
      vBroadcastX op;
      vBroadcastX::Decode(pc, head, op);
      BroadcastX<uint32_t>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count),
                           NarrowU32(op.lead_num), NarrowU32(op.iter_num), NarrowU32(op.lead_pad));
      break;
    }
    case F_BROADCAST_Y: {
      vBroadcastY op;
      vBroadcastY::Decode(pc, head, op);
      BroadcastY(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.iter_num),
                  NarrowU32(op.dup_num), NarrowU32(op.dup_stride));
      break;
    }
    case F_CAST_FP32_TO_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<F16Tag, F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtF32ToF16{});
      break;
    }
    case F_CAST_FP32_TO_BF16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<BF16Tag, F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtF32ToBF16{});
      break;
    }
    case F_CAST_FP32_TO_INT32: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<I32Tag, F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtF32ToI32{});
      break;
    }
    case F_CAST_FP16_TO_BOOL: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<BoolTag, F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtF16ToBool{});
      break;
    }
    case F_CAST_FP16_TO_FP32: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<F32Tag, F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtF16ToF32{});
      break;
    }
    case F_CAST_FP16_TO_INT32: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<I32Tag, F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtF16ToI32{});
      break;
    }
    case F_CAST_BF16_TO_FP32: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<F32Tag, BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtBF16ToF32{});
      break;
    }
    case F_CAST_BF16_TO_INT32: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<I32Tag, BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtBF16ToI32{});
      break;
    }
    case F_CAST_INT32_TO_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<F16Tag, I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtI32ToF16{});
      break;
    }
    case F_CAST_INT32_TO_FP32: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<F32Tag, I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtI32ToF32{});
      break;
    }
    case F_CAST_BOOL_TO_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      CastOp<F16Tag, BoolTag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CvtBoolToF16{});
      break;
    }
    case F_SQRT: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), SqrtOp{});
      break;
    }
    case F_SQRT_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), SqrtOp{});
      break;
    }
    case F_ABS: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), AbsFOp{});
      break;
    }
    case F_ABS_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), AbsFOp{});
      break;
    }
    case F_ABS_INT32: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), AbsIOp{});
      break;
    }
    case F_LOG: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), LogOp{});
      break;
    }
    case F_LOG_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), LogOp{});
      break;
    }
    case F_EXP: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), ExpOp{});
      break;
    }
    case F_EXP_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), ExpOp{});
      break;
    }
    case F_ROUND: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), RoundOp{});
      break;
    }
    case F_FLOOR: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), FloorOp{});
      break;
    }
    case F_CEIL: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), CeilOp{});
      break;
    }
    case F_TRUNC: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), TruncOp{});
      break;
    }
    case F_ISFINITE: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), IsFiniteOp{});
      break;
    }
    case F_ISFINITE_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), IsFiniteOp{});
      break;
    }
    case F_ISFINITE_BF16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), IsFiniteOp{});
      break;
    }
    case F_LOGICAL_NOT_BOOL: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<BoolTag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), NotBoolOp{});
      break;
    }
    case F_ADDS: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<float>(pc), AddOp{});
      break;
    }
    case F_ADDS_FP16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), F16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), AddOp{});
      break;
    }
    case F_ADDS_BF16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), BF16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), AddOp{});
      break;
    }
    case F_ADDS_INT32: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<int32_t>(pc), AddOp{});
      break;
    }
    case F_MULS: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<float>(pc), MulOp{});
      break;
    }
    case F_MULS_FP16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), F16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), MulOp{});
      break;
    }
    case F_MULS_BF16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), BF16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), MulOp{});
      break;
    }
    case F_MULS_INT32: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<int32_t>(pc), MulOp{});
      break;
    }
    case F_DIVS: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<float>(pc), DivOp{});
      break;
    }
    case F_DIVS_FP16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), F16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), DivOp{});
      break;
    }
    case F_SDIV: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<float>(pc), DivLeftOp{});
      break;
    }
    case F_SDIV_FP16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), F16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), DivLeftOp{});
      break;
    }
    case F_MAXS: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<float>(pc), MaxOp{});
      break;
    }
    case F_MAXS_FP16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), F16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), MaxOp{});
      break;
    }
    case F_MAXS_BF16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), BF16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), MaxOp{});
      break;
    }
    case F_MAXS_INT32: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<int32_t>(pc), MaxOp{});
      break;
    }
    case F_MINS: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<float>(pc), MinOp{});
      break;
    }
    case F_MINS_FP16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), F16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), MinOp{});
      break;
    }
    case F_MINS_BF16: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), BF16ToF32(vBinaryS::GetScalar<uint16_t>(pc)), MinOp{});
      break;
    }
    case F_MINS_INT32: {
      vBinaryS op;
      vBinaryS::Decode(pc, head, op);
      BinarySOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vBinaryS::GetScalar<int32_t>(pc), MinOp{});
      break;
    }
    case F_CMPS: {
      vCompareS op;
      vCompareS::Decode(pc, head, op);
      CmpSOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vCompareS::GetScalar<float>(pc), NarrowU32(op.type));
      break;
    }
    case F_CMPS_FP16: {
      vCompareS op;
      vCompareS::Decode(pc, head, op);
      CmpSOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), F16ToF32(vCompareS::GetScalar<uint16_t>(pc)), NarrowU32(op.type));
      break;
    }
    case F_CMPS_BF16: {
      vCompareS op;
      vCompareS::Decode(pc, head, op);
      CmpSOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), BF16ToF32(vCompareS::GetScalar<uint16_t>(pc)), NarrowU32(op.type));
      break;
    }
    case F_CMPS_INT32: {
      vCompareS op;
      vCompareS::Decode(pc, head, op);
      CmpSOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vCompareS::GetScalar<int32_t>(pc), NarrowU32(op.type));
      break;
    }
    case F_CMPS_BOOL: {
      vCompareS op;
      vCompareS::Decode(pc, head, op);
      CmpSOp<BoolTag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), vCompareS::GetScalar<uint8_t>(pc), NarrowU32(op.type));
      break;
    }
    case F_ADD: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), AddOp{});
      break;
    }
    case F_ADD_FP16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), AddOp{});
      break;
    }
    case F_ADD_BF16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), AddOp{});
      break;
    }
    case F_ADD_INT32: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), AddOp{});
      break;
    }
    case F_SUB: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), SubOp{});
      break;
    }
    case F_SUB_FP16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), SubOp{});
      break;
    }
    case F_SUB_BF16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), SubOp{});
      break;
    }
    case F_SUB_INT32: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), SubOp{});
      break;
    }
    case F_MUL: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MulOp{});
      break;
    }
    case F_MUL_FP16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MulOp{});
      break;
    }
    case F_MUL_BF16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MulOp{});
      break;
    }
    case F_MUL_INT32: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MulOp{});
      break;
    }
    case F_DIV: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), DivOp{});
      break;
    }
    case F_DIV_FP16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), DivOp{});
      break;
    }
    case F_MIN: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MinOp{});
      break;
    }
    case F_MIN_FP16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MinOp{});
      break;
    }
    case F_MIN_BF16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MinOp{});
      break;
    }
    case F_MIN_INT32: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MinOp{});
      break;
    }
    case F_MAX: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MaxOp{});
      break;
    }
    case F_MAX_FP16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MaxOp{});
      break;
    }
    case F_MAX_BF16: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MaxOp{});
      break;
    }
    case F_MAX_INT32: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), MaxOp{});
      break;
    }
    case F_CMP: {
      vCompare op;
      vCompare::Decode(pc, head, op);
      CmpOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), static_cast<int>(NarrowU32(op.type)));
      break;
    }
    case F_CMP_FP16: {
      vCompare op;
      vCompare::Decode(pc, head, op);
      CmpOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), static_cast<int>(NarrowU32(op.type)));
      break;
    }
    case F_CMP_BF16: {
      vCompare op;
      vCompare::Decode(pc, head, op);
      CmpOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), static_cast<int>(NarrowU32(op.type)));
      break;
    }
    case F_CMP_INT32: {
      vCompare op;
      vCompare::Decode(pc, head, op);
      CmpOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), static_cast<int>(NarrowU32(op.type)));
      break;
    }
    case F_CMP_BOOL: {
      vCompare op;
      vCompare::Decode(pc, head, op);
      CmpOp<BoolTag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), static_cast<int>(NarrowU32(op.type)));
      break;
    }
    case F_SEL: {
      vSelect op;
      vSelect::Decode(pc, head, op);
      SelectOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.cond), NarrowU32(op.count));
      break;
    }
    case F_SEL_FP16: {
      vSelect op;
      vSelect::Decode(pc, head, op);
      SelectOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.cond), NarrowU32(op.count));
      break;
    }
    case F_SEL_BF16: {
      vSelect op;
      vSelect::Decode(pc, head, op);
      SelectOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.cond), NarrowU32(op.count));
      break;
    }
    case F_SEL_INT32: {
      vSelect op;
      vSelect::Decode(pc, head, op);
      SelectOp<I32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.cond), NarrowU32(op.count));
      break;
    }
    case F_POW: {
      vBinaryWS op;
      vBinaryWS::Decode(pc, head, op);
      BinaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), PowOp{});
      break;
    }
    case F_LOGICAL_AND_BOOL: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<BoolTag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), AndOp{});
      break;
    }
    case F_LOGICAL_OR_BOOL: {
      vBinary op;
      vBinary::Decode(pc, head, op);
      BinaryOp<BoolTag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.xm), NarrowU32(op.count), OrOp{});
      break;
    }
    case F_CLR_PAD:
      ClearPadOp(ctx, pc, head, is_last);
      break;
    case F_RSUM_X:
      ReduceSumXOp(ctx, pc, head, is_last);
      break;
    case F_RSUM_Y:
      ReduceSumYOp(ctx, pc, head, is_last);
      break;
    case F_ATOMICCUM:
      AtomicCumOp(ctx, pc, head, tile_idx, is_begin);
      break;
    case F_FMA: {
      vFma op;
      vFma::Decode(pc, head, op);
      FmaOp(ctx, op);
      break;
    }
    case F_TANH: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), TanhOp{});
      break;
    }
    case F_TANH_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), TanhOp{});
      break;
    }
    case F_TANH_BF16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), TanhOp{});
      break;
    }
    case F_SIGMOID: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F32Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), SigmoidOp{});
      break;
    }
    case F_SIGMOID_FP16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<F16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), SigmoidOp{});
      break;
    }
    case F_SIGMOID_BF16: {
      vUnary op;
      vUnary::Decode(pc, head, op);
      UnaryOp<BF16Tag>(ctx, NarrowU32(op.xd), NarrowU32(op.xn), NarrowU32(op.count), SigmoidOp{});
      break;
    }
    default:
      TrapUnsupported(id, head, pc);
      break;
  }
}
}  // namespace

template <typename Value>
struct PwRegisters;

template <uint32_t Lanes>
struct alignas(Lanes * sizeof(float)) PointwiseValues {
  using Tag = F32Tag;
  using Registers = PwRegisters<PointwiseValues<Lanes>>;
  static constexpr uint32_t kLanes = Lanes;
  static constexpr uint32_t kElements = Lanes;

  float v[Lanes];

  __device__ __forceinline__ static PointwiseValues Splat(float scalar) {
    PointwiseValues result;
#pragma unroll
    for (uint32_t i = 0; i < Lanes; ++i) result.v[i] = scalar;
    return result;
  }

  __device__ __forceinline__ static PointwiseValues SplatBroadcast(uint32_t bits) {
    return Splat(__uint_as_float(bits));
  }

  __device__ __forceinline__ static PointwiseValues LoadAligned(const vPwAccess &op, uint32_t index) {
    auto base = reinterpret_cast<const float *>(op.gm);
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
        return *reinterpret_cast<const PointwiseValues *>(base + index);
      case vPwAccess::kAccBroadcastX:
        return Splat(base[index / op.br0]);
      case vPwAccess::kAccBroadcastY:
        return *reinterpret_cast<const PointwiseValues *>(base + index % op.br0);
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t block = inner * op.br1;
        const uint32_t outer = index / block;
        return *reinterpret_cast<const PointwiseValues *>(base + outer * inner + index % inner);
      }
      case vPwAccess::kAccBroadcastAll:
        return Splat(base[0]);
      default:
        __builtin_unreachable();
    }
  }

  __device__ __forceinline__ static PointwiseValues LoadUnaligned(const vPwAccess &op, uint32_t index,
                                                                  uint32_t remaining) {
    auto base = reinterpret_cast<const float *>(op.gm);
    PointwiseValues result{};
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.v[i] = base[index + i];
        }
        return result;
      case vPwAccess::kAccBroadcastX: {
        uint32_t src = index / op.br0;
        uint32_t pos = index - src * op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.v[i] = base[src];
          if (++pos == op.br0) {
            ++src;
            pos = 0;
          }
        }
        return result;
      }
      case vPwAccess::kAccBroadcastY: {
        uint32_t src = index % op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.v[i] = base[src];
          if (++src == op.br0) src = 0;
        }
        return result;
      }
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t mid = op.br1;
        const uint32_t block = inner * mid;
        uint32_t outer = index / block;
        const uint32_t rem = index - outer * block;
        uint32_t mid_pos = rem / inner;
        uint32_t inner_pos = rem - mid_pos * inner;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.v[i] = base[outer * inner + inner_pos];
          if (++inner_pos == inner) {
            inner_pos = 0;
            if (++mid_pos == mid) {
              mid_pos = 0;
              ++outer;
            }
          }
        }
        return result;
      }
      case vPwAccess::kAccBroadcastAll:
        return Splat(base[0]);
      default:
        __builtin_unreachable();
    }
  }

  __device__ __forceinline__ void StoreAligned(const vPwAccess &op, uint32_t index) const {
    auto base = reinterpret_cast<float *>(op.gm);
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
        *reinterpret_cast<PointwiseValues *>(base + index) = *this;
        break;
      case vPwAccess::kAccBroadcastX:
        if (index % op.br0 == 0) base[index / op.br0] = v[0];
        break;
      case vPwAccess::kAccBroadcastY:
        if (index / op.br0 == 0) {
          *reinterpret_cast<PointwiseValues *>(base + index % op.br0) = *this;
        }
        break;
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t mid = op.br1;
        const uint32_t block = inner * mid;
        const uint32_t outer = index / block;
        const uint32_t inner_index = index / inner;
        if (inner_index - outer * mid == 0) {
          auto offset = outer * inner + (index - inner_index * inner);
          *reinterpret_cast<PointwiseValues *>(base + offset) = *this;
        }
        break;
      }
      case vPwAccess::kAccBroadcastAll:
        if (index == 0) base[0] = v[0];
        break;
      default:
        __builtin_unreachable();
    }
  }

  __device__ __forceinline__ void StoreUnaligned(const vPwAccess &op, uint32_t index, uint32_t remaining) const {
    auto base = reinterpret_cast<float *>(op.gm);
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) base[index + i] = v[i];
        }
        break;
      case vPwAccess::kAccBroadcastX: {
        uint32_t src = index / op.br0;
        uint32_t pos = index - src * op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining && pos == 0) base[src] = v[i];
          if (++pos == op.br0) {
            pos = 0;
            ++src;
          }
        }
        break;
      }
      case vPwAccess::kAccBroadcastY: {
        uint32_t outer = index / op.br0;
        uint32_t pos = index - outer * op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining && outer == 0) base[pos] = v[i];
          if (++pos == op.br0) {
            pos = 0;
            ++outer;
          }
        }
        break;
      }
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t mid = op.br1;
        const uint32_t block = inner * mid;
        uint32_t outer = index / block;
        const uint32_t rem = index - outer * block;
        uint32_t mid_pos = rem / inner;
        uint32_t inner_pos = rem - mid_pos * inner;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining && mid_pos == 0) base[outer * inner + inner_pos] = v[i];
          if (++inner_pos == inner) {
            inner_pos = 0;
            if (++mid_pos == mid) {
              mid_pos = 0;
              ++outer;
            }
          }
        }
        break;
      }
      case vPwAccess::kAccBroadcastAll:
        if (index == 0) base[0] = v[0];
        break;
      default:
        __builtin_unreachable();
    }
  }
};



template <uint32_t Lanes, typename F>
__device__ __forceinline__ PointwiseValues<Lanes> ApplyUnary(PointwiseValues<Lanes> value, F f) {
#pragma unroll
  for (auto &lane : value.v) lane = f(lane);
  return value;
}

template <uint32_t Lanes, typename F>
__device__ __forceinline__ PointwiseValues<Lanes> ApplyBinary(PointwiseValues<Lanes> a,
                                                              PointwiseValues<Lanes> b, F f) {
#pragma unroll
  for (uint32_t i = 0; i < Lanes; ++i) a.v[i] = f(a.v[i], b.v[i]);
  return a;
}

template <uint32_t Lanes, typename F>
__device__ __forceinline__ PointwiseValues<Lanes> ApplyBinaryS(PointwiseValues<Lanes> a,
                                                               uint32_t scalar_bits, F f) {
  return ApplyBinary(a, PointwiseValues<Lanes>::Splat(__uint_as_float(scalar_bits)), f);
}

template <uint32_t Lanes, typename F>
__device__ __forceinline__ PointwiseValues<Lanes> ApplyScalarBinary(uint32_t scalar_bits,
                                                                    PointwiseValues<Lanes> b, F f) {
  return ApplyBinary(PointwiseValues<Lanes>::Splat(__uint_as_float(scalar_bits)), b, f);
}

template <typename DtypeTag, uint32_t Lanes>
struct alignas(Lanes * sizeof(uint32_t)) Pw16Values {
  using Tag = DtypeTag;
  using Registers = PwRegisters<Pw16Values<DtypeTag, Lanes>>;
  static constexpr uint32_t kLanes = Lanes;
  static constexpr uint32_t kElements = Lanes * 2;
  static_assert(Lanes > 0);

  uint32_t w[Lanes];

  __device__ __forceinline__ static Pw16Values Splat(uint16_t bits) {
    const uint32_t pair = static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
    Pw16Values result;
#pragma unroll
    for (uint32_t i = 0; i < Lanes; ++i) result.w[i] = pair;
    return result;
  }

  __device__ __forceinline__ static Pw16Values SplatBroadcast(uint32_t bits) {
    return Splat(static_cast<uint16_t>(bits));
  }

  __device__ __forceinline__ static Pw16Values LoadAligned(const vPwAccess &op, uint32_t index) {
    auto base = reinterpret_cast<const uint16_t *>(op.gm);
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
        return *reinterpret_cast<const Pw16Values *>(base + index);
      case vPwAccess::kAccBroadcastX:
        return Splat(base[index / op.br0]);
      case vPwAccess::kAccBroadcastY:
        return *reinterpret_cast<const Pw16Values *>(base + index % op.br0);
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t block = inner * op.br1;
        const uint32_t outer = index / block;
        return *reinterpret_cast<const Pw16Values *>(base + outer * inner + index % inner);
      }
      case vPwAccess::kAccBroadcastAll:
        return Splat(base[0]);
      default:
        __builtin_unreachable();
    }
  }

  __device__ __forceinline__ static Pw16Values LoadUnaligned(const vPwAccess &op, uint32_t index,
                                                             uint32_t remaining) {
    auto base = reinterpret_cast<const uint16_t *>(op.gm);
    Pw16Values result{};
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.SetLane(i, base[index + i]);
        }
        return result;
      case vPwAccess::kAccBroadcastX: {
        uint32_t src = index / op.br0;
        uint32_t pos = index - src * op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.SetLane(i, base[src]);
          if (++pos == op.br0) {
            ++src;
            pos = 0;
          }
        }
        return result;
      }
      case vPwAccess::kAccBroadcastY: {
        uint32_t src = index % op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.SetLane(i, base[src]);
          if (++src == op.br0) src = 0;
        }
        return result;
      }
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t mid = op.br1;
        const uint32_t block = inner * mid;
        uint32_t outer = index / block;
        const uint32_t rem = index - outer * block;
        uint32_t mid_pos = rem / inner;
        uint32_t inner_pos = rem - mid_pos * inner;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) result.SetLane(i, base[outer * inner + inner_pos]);
          if (++inner_pos == inner) {
            inner_pos = 0;
            if (++mid_pos == mid) {
              mid_pos = 0;
              ++outer;
            }
          }
        }
        return result;
      }
      case vPwAccess::kAccBroadcastAll:
        return Splat(base[0]);
      default:
        __builtin_unreachable();
    }
  }

  __device__ __forceinline__ uint16_t GetLane(uint32_t lane) const {
    const uint32_t word = w[lane >> 1];
    return static_cast<uint16_t>((word >> ((lane & 1u) * 16u)) & 0xffffu);
  }

  __device__ __forceinline__ void SetLane(uint32_t lane, uint16_t bits) {
    const uint32_t shift = (lane & 1u) * 16u;
    uint32_t &word = w[lane >> 1];
    word = (word & ~(0xffffu << shift)) | (static_cast<uint32_t>(bits) << shift);
  }

  __device__ __forceinline__ void StoreAligned(const vPwAccess &op, uint32_t index) const {
    auto base = reinterpret_cast<uint16_t *>(op.gm);
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
        *reinterpret_cast<Pw16Values *>(base + index) = *this;
        break;
      case vPwAccess::kAccBroadcastX:
        if (index % op.br0 == 0) base[index / op.br0] = GetLane(0);
        break;
      case vPwAccess::kAccBroadcastY:
        if (index / op.br0 == 0) {
          *reinterpret_cast<Pw16Values *>(base + index % op.br0) = *this;
        }
        break;
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t mid = op.br1;
        const uint32_t block = inner * mid;
        const uint32_t outer = index / block;
        const uint32_t inner_index = index / inner;
        if (inner_index - outer * mid == 0) {
          auto offset = outer * inner + (index - inner_index * inner);
          *reinterpret_cast<Pw16Values *>(base + offset) = *this;
        }
        break;
      }
      case vPwAccess::kAccBroadcastAll:
        if (index == 0) base[0] = GetLane(0);
        break;
      default:
        __builtin_unreachable();
    }
  }

  __device__ __forceinline__ void StoreUnaligned(const vPwAccess &op, uint32_t index, uint32_t remaining) const {
    auto base = reinterpret_cast<uint16_t *>(op.gm);
    switch (op.acc_type) {
      case vPwAccess::kAccDense:
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining) base[index + i] = GetLane(i);
        }
        break;
      case vPwAccess::kAccBroadcastX: {
        uint32_t src = index / op.br0;
        uint32_t pos = index - src * op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining && pos == 0) base[src] = GetLane(i);
          if (++pos == op.br0) {
            pos = 0;
            ++src;
          }
        }
        break;
      }
      case vPwAccess::kAccBroadcastY: {
        uint32_t outer = index / op.br0;
        uint32_t pos = index - outer * op.br0;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining && outer == 0) base[pos] = GetLane(i);
          if (++pos == op.br0) {
            pos = 0;
            ++outer;
          }
        }
        break;
      }
      case vPwAccess::kAccBroadcastM: {
        const uint32_t inner = op.br0;
        const uint32_t mid = op.br1;
        const uint32_t block = inner * mid;
        uint32_t outer = index / block;
        const uint32_t rem = index - outer * block;
        uint32_t mid_pos = rem / inner;
        uint32_t inner_pos = rem - mid_pos * inner;
#pragma unroll
        for (uint32_t i = 0; i < kElements; ++i) {
          if (i < remaining && mid_pos == 0) base[outer * inner + inner_pos] = GetLane(i);
          if (++inner_pos == inner) {
            inner_pos = 0;
            if (++mid_pos == mid) {
              mid_pos = 0;
              ++outer;
            }
          }
        }
        break;
      }
      case vPwAccess::kAccBroadcastAll:
        if (index == 0) base[0] = GetLane(0);
        break;
      default:
        __builtin_unreachable();
    }
  }
};

constexpr uint32_t kPointwiseFastSlot = 0;

template <uint32_t Lanes>
struct PwRegisters<PointwiseValues<Lanes>> {
  PointwiseValues<Lanes> slots[kPointwiseRegs];

  __device__ __forceinline__ PointwiseValues<Lanes> ReadSlot(uint32_t slot) const {
    if (slot == kPointwiseFastSlot) return slots[kPointwiseFastSlot];
    PointwiseValues<Lanes> value;
#pragma unroll
    for (uint32_t i = kPointwiseFastSlot + 1; i < kPointwiseRegs; ++i) {
      if (slot == i) value = slots[i];
    }
    return value;
  }

  __device__ __forceinline__ void WriteSlot(uint32_t slot, PointwiseValues<Lanes> value) {
    if (slot == kPointwiseFastSlot) {
      slots[kPointwiseFastSlot] = value;
      return;
    }
#pragma unroll
    for (uint32_t i = kPointwiseFastSlot + 1; i < kPointwiseRegs; ++i) {
      if (slot == i) slots[i] = value;
    }
  }
};

template <typename Tag, uint32_t Lanes>
struct PwRegisters<Pw16Values<Tag, Lanes>> {
  Pw16Values<Tag, Lanes> r0;
  Pw16Values<Tag, Lanes> r1;
  Pw16Values<Tag, Lanes> r2;
  Pw16Values<Tag, Lanes> r3;

  __device__ __forceinline__ Pw16Values<Tag, Lanes> ReadSlot(uint32_t slot) const {
    if (slot == 0) return r0;
    if (slot == 1) return r1;
    if (slot == 2) return r2;
    if (slot == 3) return r3;
    __builtin_unreachable();
  }

  __device__ __forceinline__ void WriteSlot(uint32_t slot, Pw16Values<Tag, Lanes> value) {
    if (slot == 0) {
      r0 = value;
      return;
    }
    if (slot == 1) {
      r1 = value;
      return;
    }
    if (slot == 2) {
      r2 = value;
      return;
    }
    if (slot == 3) {
      r3 = value;
    }
  }
};

template <typename Tag>
struct Pw16WordTraits;

template <>
struct Pw16WordTraits<F16Tag> {
  using Pack = __half2;
  __device__ __forceinline__ static Pack unpack(uint32_t word) { return Half2FromBits(word); }
  __device__ __forceinline__ static uint32_t pack(Pack value) { return Half2Bits(value); }
};

template <>
struct Pw16WordTraits<BF16Tag> {
  using Pack = Bf16x2;
  __device__ __forceinline__ static Pack unpack(uint32_t word) { return Bf16x2{word}; }
  __device__ __forceinline__ static uint32_t pack(Pack value) { return value.bits; }
};

template <typename Tag>
__device__ __forceinline__ uint32_t Pw16SplatScalarWord(uint32_t bits) {
  const uint16_t input = static_cast<uint16_t>(bits);
  uint16_t output;
  if constexpr (SameType<Tag, F16Tag>::value) {
    output = F32ToF16(F16ToF32(input));
  } else {
    output = F32ToBF16(BF16ToF32(input));
  }
  return static_cast<uint32_t>(output) | (static_cast<uint32_t>(output) << 16);
}

template <typename Tag, uint32_t Lanes, typename F>
__device__ __forceinline__ Pw16Values<Tag, Lanes> ApplyUnary(Pw16Values<Tag, Lanes> value, F f) {
#pragma unroll
  for (uint32_t i = 0; i < Lanes; ++i) {
    auto packed = Pw16WordTraits<Tag>::unpack(value.w[i]);
    value.w[i] = Pw16WordTraits<Tag>::pack(f(packed));
  }
  return value;
}

template <typename Tag, uint32_t Lanes, typename F>
__device__ __forceinline__ Pw16Values<Tag, Lanes> ApplyBinary(Pw16Values<Tag, Lanes> a,
                                                              Pw16Values<Tag, Lanes> b, F f) {
#pragma unroll
  for (uint32_t i = 0; i < Lanes; ++i) {
    auto pa = Pw16WordTraits<Tag>::unpack(a.w[i]);
    auto pb = Pw16WordTraits<Tag>::unpack(b.w[i]);
    a.w[i] = Pw16WordTraits<Tag>::pack(f(pa, pb));
  }
  return a;
}

template <typename Tag, uint32_t Lanes, typename F>
__device__ __forceinline__ Pw16Values<Tag, Lanes> ApplyBinaryS(Pw16Values<Tag, Lanes> a,
                                                               uint32_t scalar_bits, F f) {
  using Pack = typename Pw16WordTraits<Tag>::Pack;
  const Pack scalar = Pw16WordTraits<Tag>::unpack(Pw16SplatScalarWord<Tag>(scalar_bits));
#pragma unroll
  for (uint32_t i = 0; i < Lanes; ++i) {
    auto pa = Pw16WordTraits<Tag>::unpack(a.w[i]);
    a.w[i] = Pw16WordTraits<Tag>::pack(f(pa, scalar));
  }
  return a;
}

template <typename Tag, uint32_t Lanes, typename F>
__device__ __forceinline__ Pw16Values<Tag, Lanes> ApplyScalarBinary(uint32_t scalar_bits,
                                                                     Pw16Values<Tag, Lanes> b, F f) {
  using Pack = typename Pw16WordTraits<Tag>::Pack;
  const Pack scalar = Pw16WordTraits<Tag>::unpack(Pw16SplatScalarWord<Tag>(scalar_bits));
#pragma unroll
  for (uint32_t i = 0; i < Lanes; ++i) {
    auto pb = Pw16WordTraits<Tag>::unpack(b.w[i]);
    b.w[i] = Pw16WordTraits<Tag>::pack(f(scalar, pb));
  }
  return b;
}

template <typename Value, typename F>
__device__ __forceinline__ void ExecuteUnary(bcodeptr_t pc, uint64_t head, typename Value::Registers &regs, F f) {
  vPwUnary op;
  op.Decode(pc, head, op);
  regs.WriteSlot(op.out_slot, ApplyUnary(regs.ReadSlot(op.in_slot), f));
}

template <typename Value, typename F>
__device__ __forceinline__ void ExecuteBinary(bcodeptr_t pc, uint64_t head, typename Value::Registers &regs, F f) {
  vPwBinary op;
  op.Decode(pc, head, op);
  auto lhs = regs.ReadSlot(op.lhs_slot);
  auto rhs = regs.ReadSlot(op.rhs_slot);
  regs.WriteSlot(op.out_slot, ApplyBinary(lhs, rhs, f));
}

template <typename Value, typename F>
__device__ __forceinline__ void ExecuteBinaryS(bcodeptr_t pc, uint64_t head, typename Value::Registers &regs, F f) {
  vPwBinaryS op;
  op.Decode(pc, head, op);
  regs.WriteSlot(op.out_slot, ApplyBinaryS(regs.ReadSlot(op.lhs_slot), op.value, f));
}

template <typename Value, typename F>
__device__ __forceinline__ void ExecuteScalarBinary(bcodeptr_t pc, uint64_t head,
                                                    typename Value::Registers &regs, F f) {
  vPwBinaryS op;
  op.Decode(pc, head, op);
  regs.WriteSlot(op.out_slot, ApplyScalarBinary(op.value, regs.ReadSlot(op.lhs_slot), f));
}

template <typename T, uint32_t Lanes>
struct alignas(sizeof(T) * Lanes) LanePack {
  T lane[Lanes];
};

template <typename Src, uint32_t Lanes>
__device__ __forceinline__ PointwiseValues<Lanes> LoadWidened(const vPwAccess &op, uint32_t index) {
  using Pack = LanePack<typename Src::S, Lanes>;
  auto packed = reinterpret_cast<const Pack *>(op.gm)[index / Lanes];
  PointwiseValues<Lanes> value;
#pragma unroll
  for (uint32_t i = 0; i < Lanes; ++i) {
    auto x = Src::get(packed.lane, i);
    value.v[i] = SameType<Src, BoolTag>::value ? x != 0 : x;
  }
  return value;
}

// Assign a complete row to each block. Only the reduction crosses threads,
// so the elementwise operands stay in registers across the broadcast.
template <typename Acc, typename Value>
__device__ __forceinline__ float SumRow(Value values, Value *row) {
  row[threadIdx.x] = values;
  __syncthreads();
  auto *data = reinterpret_cast<float *>(row);
  // Sum strided columns in order before the warp tree. Both precisions
  // use the same lane mapping, even when the input was vector-loaded.
  if (threadIdx.x < 32) {
    Acc sum = 0;
    for (uint32_t j = threadIdx.x; j < blockDim.x * Value::kLanes; j += 128) {
#pragma unroll
      for (int k = 0; k < 4; ++k) sum += data[j + k * 32];
    }
    sum = SubWarpReduceSum<32>(sum, 0xffffffffu);
    if (threadIdx.x == 0) data[0] = static_cast<float>(sum);
  }
  __syncthreads();
  return data[0];
}

template <typename Value, bool Mixed = false, bool Row = false>
__device__ __forceinline__ void RunPointwise(const vPwProgram &program) {
  using Tag = typename Value::Tag;
  constexpr uint32_t Lanes = Value::kLanes;
  constexpr uint32_t Elements = Value::kElements;
  constexpr bool kF32 = SameType<Tag, F32Tag>::value;
  constexpr bool kF16 = SameType<Tag, F16Tag>::value;
  uint32_t dense = (blockIdx.x * blockDim.x + threadIdx.x) * Elements;
  if (dense >= program.elements) return;

  typename Value::Registers regs;
  auto pc = const_cast<uint64_t *>(program.code);
  for (uint32_t i = 0; i < program.insn_num; ++i, ++pc) {
    uint64_t head = pc[0];
    uint32_t id = head & 0xffu;
    // The loop advances past the header. Only memory instructions have extra words.
    auto decode_access = [&]() {
      vPwAccess op;
      vPwAccess::Decode(pc, head, op);
      pc += vPwAccess::kWords - 1;
      return op;
    };
    switch (id) {
      case V_PW_LOAD: {
        auto op = decode_access();
        if constexpr (Mixed) {
          if (op.acc_type == vPwAccess::kAccDenseHalf) {
            regs.WriteSlot(op.slot, LoadWidened<F16Tag, Lanes>(op, dense));
            break;
          }
          if (op.acc_type == vPwAccess::kAccDenseBool) {
            regs.WriteSlot(op.slot, LoadWidened<BoolTag, Lanes>(op, dense));
            break;
          }
        }
        regs.WriteSlot(op.slot, Value::LoadAligned(op, dense));
        break;
      }
      case V_PW_STORE: {
        auto op = decode_access();
        if constexpr (Mixed) {
          if (op.acc_type == vPwAccess::kAccDenseHalf) {
            auto value = regs.ReadSlot(op.slot);
            using Pack = LanePack<F16Tag::S, Lanes>;
            Pack half;
#pragma unroll
            for (uint32_t k = 0; k < Lanes; ++k) F16Tag::set(half.lane, k, value.v[k]);
            reinterpret_cast<Pack *>(op.gm)[dense / Lanes] = half;
            break;
          }
        }
        regs.ReadSlot(op.slot).StoreAligned(op, dense);
        break;
      }
      case V_PW_SUM:
        if constexpr (Row) {
          vPwUnary op;
          op.Decode(pc, head, op);
          auto input = regs.ReadSlot(op.in_slot);
          __shared__ Value row[vPwProgram::kMaxRowSize / Lanes];
          auto sum = (program.flags & vPwProgram::FP32_SUM) ? SumRow<float>(input, row) : SumRow<double>(input, row);
          regs.WriteSlot(op.out_slot, Value::Splat(sum));
        }
        break;
      case V_PW_ROUND_HALF:
        if constexpr (Mixed) ExecuteUnary<Value>(pc, head, regs, RoundHalfOp{});
        break;
      case V_PW_LOAD_UNALIGN:
        if constexpr (Lanes == 4) {
          auto op = decode_access();
          regs.WriteSlot(op.slot, Value::LoadUnaligned(op, dense, program.elements - dense));
        } else {
          __trap();
        }
        break;
      case V_PW_STORE_UNALIGN:
        if constexpr (Lanes == 4) {
          auto op = decode_access();
          regs.ReadSlot(op.slot).StoreUnaligned(op, dense, program.elements - dense);
        } else {
          __trap();
        }
        break;
      case V_PW_TANH:
        ExecuteUnary<Value>(pc, head, regs, TanhOp{});
        break;
      case V_PW_SIGMOID:
        ExecuteUnary<Value>(pc, head, regs, SigmoidOp{});
        break;
      case V_PW_SQRT:
        if constexpr (kF32 || kF16) {
          ExecuteUnary<Value>(pc, head, regs, SqrtOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_ABS:
        if constexpr (kF32 || kF16) {
          ExecuteUnary<Value>(pc, head, regs, AbsFOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_LOG:
        if constexpr (kF32 || kF16) {
          ExecuteUnary<Value>(pc, head, regs, LogOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_EXP:
        if constexpr (kF32 || kF16) {
          ExecuteUnary<Value>(pc, head, regs, ExpOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_ROUND:
        if constexpr (kF32) {
          ExecuteUnary<Value>(pc, head, regs, RoundOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_FLOOR:
        if constexpr (kF32) {
          ExecuteUnary<Value>(pc, head, regs, FloorOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_CEIL:
        if constexpr (kF32) {
          ExecuteUnary<Value>(pc, head, regs, CeilOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_TRUNC:
        if constexpr (kF32) {
          ExecuteUnary<Value>(pc, head, regs, TruncOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_ISFINITE:
        if constexpr (kF32 || kF16) {
          ExecuteUnary<Value>(pc, head, regs, IsFiniteOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_ADD:
        ExecuteBinary<Value>(pc, head, regs, AddOp{});
        break;
      case V_PW_SUB:
        ExecuteBinary<Value>(pc, head, regs, SubOp{});
        break;
      case V_PW_MUL:
        ExecuteBinary<Value>(pc, head, regs, MulOp{});
        break;
      case V_PW_DIV:
        if constexpr (kF32 || kF16) {
          ExecuteBinary<Value>(pc, head, regs, DivOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_MIN:
        ExecuteBinary<Value>(pc, head, regs, MinOp{});
        break;
      case V_PW_MAX:
        ExecuteBinary<Value>(pc, head, regs, MaxOp{});
        break;
      case V_PW_POW:
        if constexpr (kF32) {
          ExecuteBinary<Value>(pc, head, regs, PowOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_ADDS:
        ExecuteBinaryS<Value>(pc, head, regs, AddOp{});
        break;
      case V_PW_MULS:
        ExecuteBinaryS<Value>(pc, head, regs, MulOp{});
        break;
      case V_PW_DIVS:
        if constexpr (kF32 || kF16) {
          ExecuteBinaryS<Value>(pc, head, regs, DivOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_SDIV:
        if constexpr (kF32 || kF16) {
          ExecuteScalarBinary<Value>(pc, head, regs, DivOp{});
        } else {
          __trap();
        }
        break;
      case V_PW_MINS:
        ExecuteBinaryS<Value>(pc, head, regs, MinOp{});
        break;
      case V_PW_MAXS:
        ExecuteBinaryS<Value>(pc, head, regs, MaxOp{});
        break;
      case V_PW_FMA: {
        if constexpr (kF32) {
          vPwTernary op;
          op.Decode(pc, head, op);
          auto a = regs.ReadSlot(op.lhs_slot);
          auto b = regs.ReadSlot(op.rhs_slot);
          auto c = regs.ReadSlot(op.xhs_slot);
#pragma unroll
          for (uint32_t lane = 0; lane < Lanes; ++lane) {
            a.v[lane] = __fmaf_rn(op.negate_product ? -a.v[lane] : a.v[lane], b.v[lane], c.v[lane]);
          }
          regs.WriteSlot(op.out_slot, a);
        } else {
          __trap();
        }
        break;
      }
      case V_PW_AXPY: {
        if constexpr (kF32) {
          vPwAxpy op;
          op.Decode(pc, head, op);
          auto a = regs.ReadSlot(op.lhs_slot);
          auto b = regs.ReadSlot(op.rhs_slot);
          const float scalar = __uint_as_float(op.scalar);
#pragma unroll
          for (uint32_t lane = 0; lane < Lanes; ++lane) {
            const float lhs = op.negate_product ? -a.v[lane] : a.v[lane];
            a.v[lane] = op.scalar_factor ? __fmaf_rn(lhs, scalar, b.v[lane]) : __fmaf_rn(lhs, b.v[lane], scalar);
          }
          regs.WriteSlot(op.out_slot, a);
        } else {
          __trap();
        }
        break;
      }
      case V_PW_BROADCASTS: {
        vPwBroadcastS op;
        op.Decode(pc, head, op);
        regs.WriteSlot(op.out_slot, Value::SplatBroadcast(op.value));
        break;
      }
      default:
        return;
    }
  }
}

__global__ void dvm_vm_gpu_packed_row(__grid_constant__ const vPwProgram program) {
  RunPointwise<PointwiseValues<vPwProgram::kRowLanes>, true, true>(program);
}

template <uint32_t Lanes, bool Mixed = false>
__global__ void dvm_vm_gpu_packed_code(__grid_constant__ const vPwProgram program) {
  RunPointwise<PointwiseValues<Lanes>, Mixed>(program);
}

template <uint32_t Lanes>
__global__ void dvm_vm_gpu_packed_fp16(__grid_constant__ const vPwProgram program) {
  RunPointwise<Pw16Values<F16Tag, Lanes>>(program);
}

template <uint32_t Lanes>
__global__ void dvm_vm_gpu_packed_bf16(__grid_constant__ const vPwProgram program) {
  RunPointwise<Pw16Values<BF16Tag, Lanes>>(program);
}

__global__ void dvm_vm_gpu(__grid_constant__ const VmParam param) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint64_t *code = const_cast<uint64_t *>(param.code);
  uint64_t entry = code[1];
  if (entry & V_ENTRY_FLAG_EXTERN_CODE) {
    code = reinterpret_cast<uint64_t *>(code[0]);
  }
  VmCtx ctx;
  ctx.ub = smem;

  uint8_t *base_body = reinterpret_cast<uint8_t *>(code + 2);
  uint32_t bid = blockIdx.x;
  uint32_t bnum = gridDim.x;
  uint32_t ktype = static_cast<uint32_t>(entry & V_ENTRY_MASK_TYPE);

  if (ktype == V_ENTRY_TYPE_P) {
    uint32_t lookup_offset = static_cast<uint32_t>((entry >> V_ENTRY_P_AIV_LKUP_OFFSET) & V_ENTRY_P_LKUP_MASK);
    uint8_t prog_offset = base_body[lookup_offset + bid];
    if (prog_offset == V_ENTRY_P_LKUP_INVALID) {
      return;
    }
    const uint64_t *prog = reinterpret_cast<const uint64_t *>(base_body) + prog_offset;
    entry = prog[0];
    uint64_t data = prog[1];
    uint32_t b_begin = static_cast<uint32_t>(data & 0xffffu);
    uint32_t b_num = static_cast<uint32_t>((data >> 16) & 0xffffu);
    uint32_t body_offset = static_cast<uint32_t>((data >> 32) & 0xffffu);
    bid -= b_begin;
    bnum = b_num;
    base_body += body_offset;
    ktype = static_cast<uint32_t>(entry & V_ENTRY_MASK_TYPE);
  }

  uint64_t *body = reinterpret_cast<uint64_t *>(base_body);
  uint32_t body_tile =
    static_cast<uint32_t>((entry >> V_ENTRY_V_TILE_BODY_OFFSET) & ((1ull << V_ENTRY_V_TILE_BODY_BITS) - 1ull));
  uint32_t tail_blocks =
    static_cast<uint32_t>((entry >> V_ENTRY_V_TILE_TAIL_OFFSET) & ((1ull << V_ENTRY_V_TILE_TAIL_BITS) - 1ull));
  // The first bnum - tail_blocks blocks handle body_tile tiles, the rest handle body_tile - 1.
  uint32_t full_blocks = bnum - tail_blocks;
  uint32_t count = body_tile;
  uint32_t tile_begin = bid * body_tile;
  if (bid >= full_blocks) {
    count = body_tile - 1;
    tile_begin = full_blocks * body_tile + (bid - full_blocks) * (body_tile - 1);
  }
  uint32_t tile_idx = tile_begin;
  bool tail = (bid == bnum - 1);

  while (count != 0) {
    bool is_begin = tile_idx == tile_begin;
    bool is_end = (count == 1);
    bool is_last = tail && (count == 1);
    uint64_t *pc = body;
    for (uint64_t head = *pc; head != 0; head = *pc) {
      bcodeptr_t op_pc = pc;
      pc += (head >> V_M_HEAD_SIZE_OFFSET) & V_M_HEAD_SIZE_MASK;
      if ((head >> V_HEAD_BAR_FLAG_OFFSET) & 0x1ull) {
        __syncthreads();
      }
      RunOp(ctx, op_pc, head, tile_idx, is_begin, is_end, is_last);
    }
    if (count > 1) {
      __syncthreads();
    }
    ++tile_idx;
    --count;
  }
}

__device__ __forceinline__ float EvaluateBinary(uint32_t op, float a, float b) {
  switch (op) {
    case V_ADD: return __fadd_rn(a, b);
    case V_SUB: return __fsub_rn(a, b);
    case V_MUL: return __fmul_rn(a, b);
    case V_DIV: return __fdiv_rn(a, b);
    default: __builtin_unreachable();
  }
}

template <typename Tag>
__global__ void dvm_vm_gpu_transposed_binary(vTransposeProgram op) {
  const uint32_t tiles = op.columns / TransposeLayout::kColumns;
  const uint32_t batch = blockIdx.x / tiles;
  const uint32_t first = blockIdx.x % tiles * TransposeLayout::kColumns;
  const uint32_t base = batch * op.rows * op.columns;
  auto source = reinterpret_cast<const float *>(op.source) + (op.broadcast_batch ? 0 : base) + first * op.rows;
  __shared__ float tile[TransposeLayout::kRows][TransposeLayout::kColumns + 1];
  for (uint32_t i = threadIdx.x; i < op.rows * TransposeLayout::kColumns; i += blockDim.x) {
    tile[i % op.rows][i / op.rows] = source[i];
  }
  __syncthreads();
  using T = typename Tag::S;
  using Pack = LanePack<T, TransposeLayout::kLanes>;
  auto dense = reinterpret_cast<const T *>(op.dense);
  auto dst = reinterpret_cast<T *>(op.destination);
  constexpr uint32_t packs = TransposeLayout::kColumns / TransposeLayout::kLanes;
  for (uint32_t i = threadIdx.x; i < op.rows * packs; i += blockDim.x) {
    uint32_t row = i / packs, col = i % packs * TransposeLayout::kLanes;
    const auto offset = base + row * op.columns + first + col;
    auto values = *reinterpret_cast<const Pack *>(dense + offset);
#pragma unroll
    for (uint32_t j = 0; j < TransposeLayout::kLanes; ++j) {
      Tag::set(values.lane, j, EvaluateBinary(op.op, Tag::get(values.lane, j), tile[row][col + j]));
    }
    *reinterpret_cast<Pack *>(dst + offset) = values;
  }
}

inline constexpr uint32_t THREAD_ORDER_STEP = 64;
inline constexpr uint32_t MAX_BLOCK_PER_SM = 8;

constexpr uint32_t kPwLaneValues[] = {4, 8};
constexpr uint32_t kPwThreadValues[] = {64, 128, 256};
constexpr uint32_t kPwLaneCount = sizeof(kPwLaneValues) / sizeof(kPwLaneValues[0]);
constexpr uint32_t kPwThreadCount = sizeof(kPwThreadValues) / sizeof(kPwThreadValues[0]);

struct BlockBudget {
  uint32_t shared_limit;
  uint32_t max_threads;
};

struct GpuSystem {
  uint32_t sm_num;
  uint32_t max_block_per_sm;
  BlockBudget budgets[MAX_BLOCK_PER_SM];
  uint32_t pw_blocks_per_sm[kPwLaneCount][kPwThreadCount];
  uint32_t pw16_blocks_per_sm[kPwLaneCount][kPwThreadCount];
};

static GpuSystem g_gpu;

uint32_t SelectPwThreadLanes(uint64_t elements, uint32_t insn_num, uint32_t mem_ops, uint32_t max_lane,
                             uint32_t elems_per_lane) {
  struct PointwiseCandidate {
    uint32_t lanes{0};
    uint32_t threads{0};
    uint64_t score{0};
    uint64_t tail{0};
  };
  const uint32_t (*blocks_per_sm)[kPwThreadCount] =
    elems_per_lane == 2 ? g_gpu.pw16_blocks_per_sm : g_gpu.pw_blocks_per_sm;
  PointwiseCandidate best[kPwLaneCount];
  for (uint32_t lane_idx = 0; lane_idx < kPwLaneCount; ++lane_idx) {
    if (kPwLaneValues[lane_idx] > max_lane) break;
    for (uint32_t thread_idx = 0; thread_idx < kPwThreadCount; ++thread_idx) {
      const uint32_t blocks = blocks_per_sm[lane_idx][thread_idx];
      if (blocks == 0) break;
      auto ceil_div = [](uint64_t n, uint64_t r) { return (n - 1) / r + 1; };
      uint64_t lanes = kPwLaneValues[lane_idx];
      uint64_t threads = kPwThreadValues[thread_idx];
      const uint64_t elems_per_thread = lanes * elems_per_lane;
      const uint64_t vec_threads = ceil_div(elements, elems_per_thread);
      const uint64_t block_num = ceil_div(vec_threads, threads);
      const uint64_t waves = ceil_div(block_num, g_gpu.sm_num * blocks);
      const uint64_t tail = block_num * threads - vec_threads;
      const uint64_t score =
        ((insn_num - mem_ops) * (1 + elems_per_thread) + mem_ops * (1 + elems_per_thread / 2)) * waves;
      if (auto &b = best[lane_idx]; !b.lanes || score < b.score || (score == b.score && tail < b.tail)) {
        b.lanes = lanes;
        b.threads = threads;
        b.score = score;
        b.tail = tail;
      }
    }
  }
  auto make_out = [](uint32_t lanes, uint32_t thread) { return thread << 16 | lanes; };
  PointwiseCandidate chosen;
  for (uint32_t lane_idx = 0; lane_idx < kPwLaneCount; ++lane_idx) {
    const auto &b = best[lane_idx];
    if (!b.lanes) continue;
    if (!chosen.lanes || b.score * 100 < chosen.score * 95) chosen = b;
  }
  if (!chosen.lanes) {
    return make_out(kPointwiseDefaultLanes, kPointwiseDefaultThreads);
  }
  // Scalar-heavy long chains benefit from the wider per-thread vector even when
  // the occupancy model alone would favor lane 4.
  if (mem_ops <= 2 && insn_num >= 12) {
    for (uint32_t lane_idx = kPwLaneCount; lane_idx-- > 0;) {
      if (best[lane_idx].lanes) {
        chosen = best[lane_idx];
        break;
      }
    }
  }
  return make_out(chosen.lanes, chosen.threads);
}

int LaunchTranspose(const vTransposeProgram &program, uint32_t block_dim, uint32_t threads, void *stream) {
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  if (program.half_destination) {
    dvm_vm_gpu_transposed_binary<F16Tag><<<block_dim, threads, 0, cuda_stream>>>(program);
  } else {
    dvm_vm_gpu_transposed_binary<F32Tag><<<block_dim, threads, 0, cuda_stream>>>(program);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

int LaunchPointwise(const vPwProgram &program, uint32_t block_dim, uint32_t threads, void *stream) {
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  uint32_t lanes = program.lanes;
  if (program.flags & vPwProgram::ROW_SUM) {
    dvm_vm_gpu_packed_row<<<block_dim, threads, 0, cuda_stream>>>(program);
  } else if (program.flags & vPwProgram::MIXED_IO) {
    dvm_vm_gpu_packed_code<vPwProgram::kRowLanes, true><<<block_dim, threads, 0, cuda_stream>>>(program);
  } else if (program.dtype == vPwProgram::DTYPE_FP32) {
    if (lanes == 4) {
      dvm_vm_gpu_packed_code<4><<<block_dim, threads, 0, cuda_stream>>>(program);
    } else {
      dvm_vm_gpu_packed_code<8><<<block_dim, threads, 0, cuda_stream>>>(program);
    }
  } else if (program.dtype == vPwProgram::DTYPE_FP16) {
    if (lanes == 4) {
      dvm_vm_gpu_packed_fp16<4><<<block_dim, threads, 0, cuda_stream>>>(program);
    } else {
      dvm_vm_gpu_packed_fp16<8><<<block_dim, threads, 0, cuda_stream>>>(program);
    }
  } else {
    if (lanes == 4) {
      dvm_vm_gpu_packed_bf16<4><<<block_dim, threads, 0, cuda_stream>>>(program);
    } else {
      dvm_vm_gpu_packed_bf16<8><<<block_dim, threads, 0, cuda_stream>>>(program);
    }
  }
  return static_cast<int>(cudaPeekAtLastError());
}

int LaunchVM(const VmParam &param, uint32_t block_dim, uint32_t threads, uint32_t shared_bytes, void *stream) {
  dvm_vm_gpu<<<block_dim, threads, shared_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(param);
  return static_cast<int>(cudaPeekAtLastError());
}

uint64_t SelectBlockThread(uint64_t op_num, uint64_t tile_num, uint64_t tile_size, uint32_t shared_bytes) {
  auto ceil_div = [](auto n, auto r) { return (n - 1) / r + 1; };
  constexpr uint64_t kDispatchCost = 1;
  constexpr uint64_t kThreadPenalty = 1;
  constexpr uint64_t kWarpSize = 32;
  const uint32_t sm_num = g_gpu.sm_num;
  const uint64_t tile_size_align = ceil_div(tile_size, THREAD_ORDER_STEP) * THREAD_ORDER_STEP;
  uint64_t best_cost = static_cast<uint64_t>(-1);
  uint64_t best_block_num = 0;
  uint64_t best_thread = 0;
  uint32_t max_block_per_sm = std::min(g_gpu.max_block_per_sm, ceil_div(static_cast<uint32_t>(tile_num), sm_num));
  for (uint32_t i = 0; i < max_block_per_sm && shared_bytes <= g_gpu.budgets[i].shared_limit; ++i) {
    uint64_t block_num = std::min(static_cast<uint64_t>(sm_num) * (i + 1), tile_num);
    uint64_t tile_per_block = ceil_div(tile_num, block_num);
    uint64_t max_threads = std::min(static_cast<uint64_t>(g_gpu.budgets[i].max_threads), tile_size_align);
    for (uint64_t threads = THREAD_ORDER_STEP; threads <= max_threads; threads *= 2) {
      uint64_t cost = (op_num * (ceil_div(tile_size, threads) + kDispatchCost) + kThreadPenalty * threads / kWarpSize) * tile_per_block;
      if (cost < best_cost || (cost == best_cost && block_num > best_block_num)) {
        best_cost = cost;
        best_block_num = block_num;
        best_thread = threads;
      }
    }
  }
  return best_block_num << 32 | best_thread;
}

template <typename Kernel>
static uint32_t QueryOccupancy(Kernel kernel, uint32_t threads) {
  int occ = 0;
  auto err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, threads, 0);
  return err == cudaSuccess ? static_cast<uint32_t>(occ) : 0;
}

int InitVM(int dev_id, SysConfig &conf) {
  cudaDeviceProp prop;
  auto err = cudaGetDeviceProperties(&prop, dev_id);
  if (err != 0) {
    return static_cast<int>(err);
  }
  g_gpu.sm_num = static_cast<uint32_t>(prop.multiProcessorCount);
  for (uint32_t lane_idx = 0; lane_idx < kPwLaneCount; ++lane_idx) {
    for (uint32_t thread_idx = 0; thread_idx < kPwThreadCount; ++thread_idx) {
      const uint32_t threads = kPwThreadValues[thread_idx];
      if (threads > static_cast<uint32_t>(prop.maxThreadsPerBlock)) {
        g_gpu.pw_blocks_per_sm[lane_idx][thread_idx] = 0;
        continue;
      }
      uint32_t occ = kPwLaneValues[lane_idx] == 4 ? QueryOccupancy(dvm_vm_gpu_packed_code<4>, threads)
                                                  : QueryOccupancy(dvm_vm_gpu_packed_code<8>, threads);
      g_gpu.pw_blocks_per_sm[lane_idx][thread_idx] = occ;
    }
  }
  for (uint32_t lane_idx = 0; lane_idx < kPwLaneCount; ++lane_idx) {
    for (uint32_t thread_idx = 0; thread_idx < kPwThreadCount; ++thread_idx) {
      const uint32_t threads = kPwThreadValues[thread_idx];
      if (threads > static_cast<uint32_t>(prop.maxThreadsPerBlock)) {
        g_gpu.pw16_blocks_per_sm[lane_idx][thread_idx] = 0;
        continue;
      }
      uint32_t fp_occ, bf_occ;
      if (lane_idx == 0) {
        fp_occ = QueryOccupancy(dvm_vm_gpu_packed_fp16<4>, threads);
        bf_occ = QueryOccupancy(dvm_vm_gpu_packed_bf16<4>, threads);
      } else {
        fp_occ = QueryOccupancy(dvm_vm_gpu_packed_fp16<8>, threads);
        bf_occ = QueryOccupancy(dvm_vm_gpu_packed_bf16<8>, threads);
      }
      g_gpu.pw16_blocks_per_sm[lane_idx][thread_idx] = std::min(fp_occ, bf_occ);
    }
  }
  uint32_t shared_mem_per_block_optin = prop.sharedMemPerBlockOptin;
  uint32_t shared_mem_per_sm = prop.sharedMemPerMultiprocessor;
  uint32_t max_threads_per_block = prop.maxThreadsPerBlock;
  uint32_t max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
  uint32_t max_blocks_per_sm = prop.maxBlocksPerMultiProcessor;
  err = cudaFuncSetAttribute(dvm_vm_gpu, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shared_mem_per_block_optin));
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  g_gpu.max_block_per_sm = std::min(max_blocks_per_sm, MAX_BLOCK_PER_SM);
  const uint32_t reserved = prop.reservedSharedMemPerBlock;
  for (uint32_t i = 0; i < g_gpu.max_block_per_sm; ++i) {
    uint32_t blocks_per_sm = i + 1;
    // Both tiling and occupancy use the dynamic bytes left after CUDA's per-block reservation.
    const uint32_t share = shared_mem_per_sm / blocks_per_sm;
    const uint32_t available = share > reserved ? share - reserved : 0;
    const uint32_t budget = std::min(available, shared_mem_per_block_optin) & ~0x3ffu;
    int max_threads = std::min(max_threads_per_block, max_threads_per_sm / blocks_per_sm);
    g_gpu.budgets[i].shared_limit = budget;
    g_gpu.budgets[i].max_threads = max_threads;
    for (int threads = THREAD_ORDER_STEP; threads <= max_threads; threads += THREAD_ORDER_STEP) {
      int occ = 0;
      err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dvm_vm_gpu, threads, budget);
      if (err != cudaSuccess) return static_cast<int>(err);
      if (occ < blocks_per_sm) {
        g_gpu.budgets[i].max_threads = threads - THREAD_ORDER_STEP;
        break;
      }
    }
  }
  const uint32_t default_block_per_sm = std::min(4u, g_gpu.max_block_per_sm);
  conf.core_num = g_gpu.sm_num * default_block_per_sm;
  conf.local_mem_size = g_gpu.budgets[default_block_per_sm - 1].shared_limit;
  conf.default_threads = g_gpu.budgets[default_block_per_sm - 1].max_threads;
  return 0;
}
}  // namespace dvm::gpu
