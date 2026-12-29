#ifdef __APPLE__
#   define ALIGN(x) .align 6
#else
#   define ALIGN(x) .align 64
#endif
// MASM calls a 64-bit GPR/XMM move movd. Keep 32-bit movd instructions distinct.
#define CN_MOVQ movq
.intel_syntax noprefix
#ifdef __APPLE__
#   define FN_PREFIX(fn) _ ## fn
.text
#else
#   define FN_PREFIX(fn) fn
.section .text
#endif
.global FN_PREFIX(cnv1_single_mainloop_asm)
.global FN_PREFIX(cnv1_double_mainloop_asm)
.global FN_PREFIX(cnv1_quad_mainloop_asm)

ALIGN(64)
FN_PREFIX(cnv1_single_mainloop_asm):
	sub rsp, 48
	mov rcx, rdi
	#include "win64/cn1/cnv1_single_main_loop.inc"
	add rsp, 48
	ret 0
	mov eax, 3735929054

ALIGN(64)
FN_PREFIX(cnv1_double_mainloop_asm):
	sub rsp, 48
	mov rcx, rdi
	#include "win64/cn1/cnv1_double_main_loop.inc"
	add rsp, 48
	ret 0
	mov eax, 3735929054

ALIGN(64)
FN_PREFIX(cnv1_quad_mainloop_asm):
	sub rsp, 48
	mov rcx, rdi
	#include "win64/cn1/cnv1_quad_main_loop.inc"
	add rsp, 48
	ret 0
	mov eax, 3735929054

#if defined(__linux__) && defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif
