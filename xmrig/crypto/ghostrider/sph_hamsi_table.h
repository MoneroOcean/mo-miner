/*
 * Hamsi-512 message expansion table (MoM). Row x of table j is the 16-word
 * expansion of message byte j holding value x; sph_hamsi_table.cpp builds
 * it at compile time.
 */

#ifndef SPH_HAMSI_TABLE_H__
#define SPH_HAMSI_TABLE_H__

#include "sph_types.h"

#ifdef __cplusplus
extern "C"{
#endif

typedef struct {
	sph_u32 rows[8][256][16];
} sph_hamsi_table;

/* Hidden: addressed PC-relative from sph_hamsi.c, like the former static tables. */
#if defined __GNUC__ && !defined _WIN32
__attribute__((visibility("hidden")))
#endif
extern const sph_hamsi_table sph_hamsi_T512;

#ifdef __cplusplus
}
#endif

#endif
