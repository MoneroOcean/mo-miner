; MASM uses movd for GPR/XMM transfers. Both assemblers accept movq for 64-bit memory stores.
CN_MOVQ TEXTEQU <movd>

_TEXT_CNV2_MAINLOOP SEGMENT PAGE READ EXECUTE
PUBLIC cnv1_single_mainloop_asm
PUBLIC cnv1_double_mainloop_asm
PUBLIC cnv1_quad_mainloop_asm

ALIGN(64)
cnv1_single_mainloop_asm PROC
	INCLUDE cn1/cnv1_single_main_loop.inc
	ret 0
	mov eax, 3735929054
cnv1_single_mainloop_asm ENDP

ALIGN(64)
cnv1_double_mainloop_asm PROC
	INCLUDE cn1/cnv1_double_main_loop.inc
	ret 0
	mov eax, 3735929054
cnv1_double_mainloop_asm ENDP

ALIGN(64)
cnv1_quad_mainloop_asm PROC
	INCLUDE cn1/cnv1_quad_main_loop.inc
	ret 0
	mov eax, 3735929054
cnv1_quad_mainloop_asm ENDP

_TEXT_CNV2_MAINLOOP ENDS
END
