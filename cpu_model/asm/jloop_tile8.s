.LBB_10:
	add	x10, x10, #1
	add	w30, w30, #1
	add	w8, w8, w20
	ldur	x12, [x29, #-120]
	cmp	x10, x12
	mov	x5, x23
	b.ge	.LBB_8
.LBB_11:
	mov	w24, #0
	ldur	w12, [x29, #-108]
	madd	w12, w30, w20, w12
	ubfiz	x12, x12, #2, #32
	ldp	x6, x14, [x29, #-80]
	ldr	x14, [x14]
	ldur	x15, [x29, #-24]
	ldr	x15, [x15]
	mul	w17, w10, w20
	add	x19, x14, w17, uxtw #2
	add	x17, x15, x6
	add	x18, x17, x12
	ldur	x0, [x29, #-64]
	ldr	x21, [x0]
	add	x7, x15, x9
	add	x22, x7, x12
	ldur	x12, [x29, #-96]
	add	x12, x14, x12
	add	x0, x21, x6
	ldur	x6, [x29, #-104]
	add	x14, x14, x6
	cmp	x17, x14
	add	x6, x21, x9
	ccmp	x12, x7, #2, lo
	cset	w7, lo
	add	x28, x15, w8, uxtw #2
	ldur	w12, [x29, #-84]
	mov	x23, x5
	mov	x14, x5
	b	.LBB_13
.LBB_12:
	add	x14, x14, #1
	add	w24, w24, #1
	add	w12, w12, w20
	cmp	x14, x4
	b.ge	.LBB_10
.LBB_13:
	add	x15, x21, w12, uxtw #2
	mov	x17, x2
	cmp	x25, #16
	b.lo	.LBB_18
.LBB_14:
	madd	w17, w24, w20, w3
	ubfiz	x17, x17, #2, #32
	add	x27, x0, x17
	add	x17, x6, x17
	cmp	x18, x17
	ccmp	x27, x22, #2, lo
	csinc	w27, w7, wzr, hs
	mov	x17, x2
	tbnz	w27, #0, .LBB_18
.LBB_15:
	add	x17, x19, x14, lsl #2
	ld1r	{ v0.4s }, [x17]
	mov	x17, x16
	mov	x27, x1
.LBB_16:
	add	x5, x15, x17
	ldp	q1, q2, [x5]
	ldp	q3, q4, [x5, #32]
	add	x5, x28, x17
	ldp	q5, q6, [x5]
	ldp	q7, q16, [x5, #32]
	fmla	v5.4s, v1.4s, v0.4s
	fmla	v6.4s, v2.4s, v0.4s
	fmla	v7.4s, v3.4s, v0.4s
	fmla	v16.4s, v4.4s, v0.4s
	stp	q5, q6, [x5]
	stp	q7, q16, [x5, #32]
	add	x17, x17, #64
	subs	x27, x27, #16
	b.ne	.LBB_16
.LBB_17:
	mov	x17, x13
	cmp	x25, x11
	b.eq	.LBB_12
.LBB_18:
	ldr	s0, [x19, x14, lsl #2]
	lsl	x5, x17, #2
	ldr	s1, [x15, x5]
	ldr	s2, [x28, x5]
	fmadd	s0, s0, s1, s2
	str	s0, [x28, x5]
	add	x17, x17, #1
	cmp	x17, x26
	b.lt	.LBB_18
	b	.LBB_12
