#pragma once

// ============================================================
// Where word w of a tile goes in shared memory.
//
// Shared memory has 32 banks, each 4 bytes wide, and word w lives
// in bank w % 32. A warp access is only free of conflicts if its
// lanes touch at most one word per bank.
//
// Leaving `pad` unused words after every 32 shifts each group of 32
// over by `pad` banks, which separates lanes that are a multiple of
// 32 words apart. Aligned runs of 32 words stay contiguous, so
// accesses that were already clean stay clean.
//
// pad has to be a multiple of 4. ptxas merges four neighbouring
// float loads into one 16-byte load, but only if it can prove the
// address is 16-byte aligned.
//
// Shared by the CUDA kernel and gpu_model/, so the model checks
// the layout the kernel really uses.
// ============================================================

#ifdef __CUDACC__
#define SMEM_FN __host__ __device__
#else
#define SMEM_FN
#endif

SMEM_FN constexpr unsigned smem_slot(unsigned w, unsigned pad) {
    return w + w / 32 * pad;
}

// The same slot for word base + off, where base depends on the thread
// and off is a constant. Only valid if the two don't carry across a
// group of 32: base % 32 + off % 32 < 32. Dividing them separately is
// what lets ptxas see that the address is aligned.
SMEM_FN constexpr unsigned smem_slot(unsigned base, unsigned off, unsigned pad) {
    return base + off + (base / 32 + off / 32) * pad;
}
