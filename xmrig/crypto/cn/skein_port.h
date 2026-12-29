#ifndef _SKEIN_PORT_H_
#define _SKEIN_PORT_H_

#include <stdint.h>
#include <string.h>

typedef unsigned int    uint_t;             /* native unsigned integer */
typedef uint8_t         u08b_t;             /*  8-bit unsigned integer */
typedef uint64_t        u64b_t;             /* 64-bit unsigned integer */

#ifndef RotL_64
#define RotL_64(x,N)    (((x) << (N)) | ((x) >> (64-(N))))
#endif

/* MoM targets little-endian x86-64 on Linux and Windows. */
#if !defined(__x86_64__) && !defined(_M_X64)
#error MoM requires x86-64
#endif
#define Skein_Swap64(w64)  (w64)
#define Skein_Put64_LSB_First(dst08,src64,bCnt) memcpy(dst08,src64,bCnt)
#define Skein_Get64_LSB_First(dst64,src08,wCnt) memcpy(dst64,src08,8*(wCnt))

#endif   /* ifndef _SKEIN_PORT_H_ */
