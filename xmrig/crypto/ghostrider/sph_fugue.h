#ifndef SPH_FUGUE_H__
#define SPH_FUGUE_H__

#include <stddef.h>
#include "sph_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_SIZE_fugue512   512

typedef struct {
	sph_u32 partial;
	unsigned partial_len;
	unsigned round_shift;
	sph_u32 S[36];
	sph_u64 bit_count;
} sph_fugue_context;

typedef sph_fugue_context sph_fugue512_context;

void sph_fugue512_init(void *cc);
void sph_fugue512(void *cc, const void *data, size_t len);
void sph_fugue512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif
