.LBB_10:
	add	x10, x10, #1
	add	w28, w28, #1
	add	w8, w8, w20
	ldur	x12, [x29, #-120]
	cmp	x10, x12
	mov	x4, x27
	b.ge	.LBB_8
.LBB_11:
	mov	w13, #0
	ldur	w12, [x29, #-108]
	madd	w12, w28, w20, w12
	ubfiz	x12, x12, #2, #32
	ldp	x5, x14, [x29, #-80]
	ldr	x14, [x14]
	ldur	x15, [x29, #-24]
	ldr	x15, [x15]
	mul	w17, w10, w20
	add	x24, x14, w17, uxtw #2
	add	x17, x15, x5
	add	x19, x17, x12
	ldur	x18, [x29, #-64]
	ldr	x18, [x18]
	add	x6, x15, x25
	add	x21, x6, x12
	ldur	x12, [x29, #-96]
	add	x12, x14, x12
	add	x22, x18, x5
	ldur	x5, [x29, #-104]
	add	x14, x14, x5
	cmp	x17, x14
	add	x5, x18, x25
	ccmp	x12, x6, #2, lo
	cset	w6, lo
	add	x7, x15, w8, uxtw #2
	ldur	w12, [x29, #-84]
	mov	x27, x4
	mov	x14, x4
	b	.LBB_13
.LBB_12:
	add	x14, x14, #1
	add	w13, w13, #1
	add	w12, w12, w20
	cmp	x14, x3
	b.ge	.LBB_10
.LBB_13:
	add	x15, x18, w12, uxtw #2
	mov	x17, x1
	cmp	x26, #16
	b.lo	.LBB_18
.LBB_14:
	madd	w17, w13, w20, w2
	ubfiz	x17, x17, #2, #32
	add	x30, x22, x17
	add	x17, x5, x17
	cmp	x19, x17
	ccmp	x30, x21, #2, lo
	csinc	w30, w6, wzr, hs
	mov	x17, x1
	tbnz	w30, #0, .LBB_18
.LBB_15:
	add	x17, x24, x14, lsl #2
	ld1r	{ v0.4s }, [x17]
	mov	x17, x16
	mov	x30, x0
.LBB_16:
	add	x4, x15, x17
	ldp	q1, q2, [x4]
	ldp	q3, q4, [x4, #32]
	add	x4, x7, x17
	ldp	q5, q6, [x4]
	ldp	q7, q16, [x4, #32]
	fmla	v5.4s, v1.4s, v0.4s
	fmla	v6.4s, v2.4s, v0.4s
	fmla	v7.4s, v3.4s, v0.4s
	fmla	v16.4s, v4.4s, v0.4s
	stp	q5, q6, [x4]
	stp	q7, q16, [x4, #32]
	sub	x30, x30, #16
	add	x17, x17, #64
	cmp	x1, x30
	b.ne	.LBB_16
.LBB_17:
	mov	x17, x11
	cbz	x9, .LBB_12
.LBB_18:
	ldr	s0, [x24, x14, lsl #2]
	lsl	x4, x17, #2
	ldr	s1, [x15, x4]
	ldr	s2, [x7, x4]
	fmadd	s0, s0, s1, s2
	str	s0, [x7, x4]
	add	x17, x17, #1
	cmp	x17, x23
	b.lt	.LBB_18
	b	.LBB_12
