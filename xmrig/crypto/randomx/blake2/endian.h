#pragma once
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER)
#define FORCE_INLINE __forceinline
#elif defined(__GNUC__)
#define FORCE_INLINE __attribute__((always_inline)) inline
#elif defined(__clang__)
#define FORCE_INLINE __inline__
#else
#define FORCE_INLINE
#endif

/* The Windows SYCL target also parses this header in its device pass. */
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error MoM requires little-endian targets
#endif

static FORCE_INLINE uint32_t load32(const void *src) {
	uint32_t w;
	memcpy(&w, src, sizeof w);
	return w;
}

static FORCE_INLINE uint64_t load64_native(const void *src) {
	uint64_t w;
	memcpy(&w, src, sizeof w);
	return w;
}

static FORCE_INLINE uint64_t load64(const void *src) {
	return load64_native(src);
}

static FORCE_INLINE void store32(void *dst, uint32_t w) {
	memcpy(dst, &w, sizeof w);
}

static FORCE_INLINE void store64_native(void *dst, uint64_t w) {
	memcpy(dst, &w, sizeof w);
}

static FORCE_INLINE void store64(void *dst, uint64_t w) {
	store64_native(dst, w);
}
