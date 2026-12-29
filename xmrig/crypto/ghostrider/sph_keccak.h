/* $Id: sph_keccak.h 216 2010-06-08 09:46:57Z tp $ */
/*
 * Keccak-512 interface (64-bit / x86-64 subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_KECCAK_H__
#define SPH_KECCAK_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include "sph_types.h"

#define SPH_SIZE_keccak512 512

typedef struct {
  unsigned char buf[72]; /* first field, for alignment */
  size_t ptr;
  sph_u64 wide[25];
} sph_keccak_context;

typedef sph_keccak_context sph_keccak512_context;

void sph_keccak512_init(void *cc);
void sph_keccak512(void *cc, const void *data, size_t len);
void sph_keccak512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif
