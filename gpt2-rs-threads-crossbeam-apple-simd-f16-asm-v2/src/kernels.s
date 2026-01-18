// ARM64 NEON f16 kernels for GPT-2 - V2 with K-loop unrolling
// Hand-optimized assembly for Apple Silicon

.global _f16_dot_product_asm
.global _f16_matmul_kernel
.global _f16_vector_add_asm

.text
.align 4

// ============================================================================
// f16_matmul_kernel - V2 with 4x K-loop unrolling + prefetch
// Computes matrix multiplication C += A * B for a block of rows
// Uses native f16 NEON with 4x8 micro-kernel
//
// Arguments:
//   x0 = pointer to C (m x n, row-major, f16)
//   x1 = pointer to A (m x k, row-major, f16)
//   x2 = pointer to B (k x n, row-major, f16)
//   x3 = m (rows of C)
//   x4 = k (inner dimension)
//   x5 = n (columns of C)
//
// Optimization: Process 4 K iterations per loop, reducing loop overhead
// and enabling better instruction pipelining
// ============================================================================
_f16_matmul_kernel:
    // Save callee-saved registers
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]

    // Save arguments
    mov     x19, x0                 // C ptr
    mov     x20, x1                 // A ptr
    mov     x21, x2                 // B ptr
    mov     x22, x3                 // m
    mov     x23, x4                 // k
    mov     x24, x5                 // n

    // Calculate strides in bytes
    lsl     x25, x5, #1             // n * 2 = C/B row stride in bytes
    lsl     x26, x4, #1             // k * 2 = A row stride in bytes

    // Precompute k/4 and k%4 for unrolled loop
    lsr     x27, x4, #2             // k / 4
    and     x28, x4, #3             // k % 4

    // Outer loop: iterate over rows of C
    mov     x9, #0                  // i = 0 (row counter)

.Lmatmul_row_loop:
    cmp     x9, x22
    b.ge    .Lmatmul_done

    // Calculate row pointers
    mul     x10, x9, x26            // i * k * 2 = A row offset
    add     x11, x20, x10           // A_row = A + offset

    mul     x10, x9, x25            // i * n * 2 = C row offset
    add     x12, x19, x10           // C_row = C + offset

    // Inner loop: process columns in blocks of 32 (4x8)
    mov     x13, #0                 // j = 0 (column counter)

.Lmatmul_col_loop:
    // Check if we have at least 32 columns remaining
    add     x14, x13, #32
    cmp     x14, x24
    b.gt    .Lmatmul_col_16

    // Load current C values (4 vectors of 8 f16 = 32 columns)
    add     x15, x12, x13, lsl #1   // C_row + j*2
    ldp     q0, q1, [x15]
    ldp     q2, q3, [x15, #32]

    // ========== K loop with 4x unrolling ==========
    mov     x16, #0                 // kk = 0 (counts groups of 4)
    cbz     x27, .Lmatmul_k_remainder_32

.Lmatmul_k_loop_32_unrolled:
    // Load 4 consecutive A values: A[i, kk*4 : kk*4+4]
    add     x17, x11, x16, lsl #3   // A_row + kk*4*2 = A_row + kk*8
    ldr     d4, [x17]               // Load 4 f16 values into d4 (lower 64 bits of v4)

    // Calculate base B pointer for kk*4
    lsl     x8, x16, #2             // kk * 4
    mul     x17, x8, x25            // kk*4 * n * 2
    add     x17, x21, x17           // B + kk*4 * n * 2
    add     x17, x17, x13, lsl #1   // B[kk*4, j]

    // Prefetch next B rows (4 cache lines ahead)
    add     x8, x17, x25, lsl #2    // B + (kk*4 + 4) rows
    prfm    pldl1keep, [x8]
    add     x8, x8, x25
    prfm    pldl1keep, [x8]

    // ----- K iteration 0 -----
    dup     v5.8h, v4.h[0]          // Broadcast A[kk*4+0]
    ldp     q16, q17, [x17]         // B[kk*4+0, j:j+16]
    ldp     q18, q19, [x17, #32]    // B[kk*4+0, j+16:j+32]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h
    fmla    v2.8h, v5.8h, v18.8h
    fmla    v3.8h, v5.8h, v19.8h

    // ----- K iteration 1 -----
    add     x17, x17, x25           // Next B row
    dup     v5.8h, v4.h[1]          // Broadcast A[kk*4+1]
    ldp     q16, q17, [x17]
    ldp     q18, q19, [x17, #32]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h
    fmla    v2.8h, v5.8h, v18.8h
    fmla    v3.8h, v5.8h, v19.8h

    // ----- K iteration 2 -----
    add     x17, x17, x25           // Next B row
    dup     v5.8h, v4.h[2]          // Broadcast A[kk*4+2]
    ldp     q16, q17, [x17]
    ldp     q18, q19, [x17, #32]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h
    fmla    v2.8h, v5.8h, v18.8h
    fmla    v3.8h, v5.8h, v19.8h

    // ----- K iteration 3 -----
    add     x17, x17, x25           // Next B row
    dup     v5.8h, v4.h[3]          // Broadcast A[kk*4+3]
    ldp     q16, q17, [x17]
    ldp     q18, q19, [x17, #32]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h
    fmla    v2.8h, v5.8h, v18.8h
    fmla    v3.8h, v5.8h, v19.8h

    add     x16, x16, #1            // kk++ (groups of 4)
    cmp     x16, x27
    b.lt    .Lmatmul_k_loop_32_unrolled

.Lmatmul_k_remainder_32:
    // Handle remaining K iterations (k % 4)
    cbz     x28, .Lmatmul_store_32

    // Calculate starting k index for remainder
    lsl     x16, x27, #2            // k_start = (k/4) * 4

.Lmatmul_k_remain_loop_32:
    cmp     x16, x23
    b.ge    .Lmatmul_store_32

    // Load A[i, kk] and broadcast
    add     x17, x11, x16, lsl #1   // A_row + kk*2
    ldr     h4, [x17]
    dup     v4.8h, v4.h[0]

    // Calculate B[kk, j] pointer
    mul     x17, x16, x25           // kk * n * 2
    add     x17, x21, x17           // B + kk * n * 2
    add     x17, x17, x13, lsl #1   // B[kk, j]

    // Load B[kk, j:j+32]
    ldp     q16, q17, [x17]
    ldp     q18, q19, [x17, #32]

    // FMA
    fmla    v0.8h, v4.8h, v16.8h
    fmla    v1.8h, v4.8h, v17.8h
    fmla    v2.8h, v4.8h, v18.8h
    fmla    v3.8h, v4.8h, v19.8h

    add     x16, x16, #1
    b       .Lmatmul_k_remain_loop_32

.Lmatmul_store_32:
    // Store results
    stp     q0, q1, [x15]
    stp     q2, q3, [x15, #32]

    add     x13, x13, #32
    b       .Lmatmul_col_loop

.Lmatmul_col_16:
    // Check if we have at least 16 columns remaining
    add     x14, x13, #16
    cmp     x14, x24
    b.gt    .Lmatmul_col_8

    // Load current C values (2 vectors of 8 f16 = 16 columns)
    add     x15, x12, x13, lsl #1
    ldp     q0, q1, [x15]

    // K loop with 4x unrolling for 16 columns
    mov     x16, #0
    cbz     x27, .Lmatmul_k_remainder_16

.Lmatmul_k_loop_16_unrolled:
    add     x17, x11, x16, lsl #3
    ldr     d4, [x17]

    lsl     x8, x16, #2
    mul     x17, x8, x25
    add     x17, x21, x17
    add     x17, x17, x13, lsl #1

    // K iter 0
    dup     v5.8h, v4.h[0]
    ldp     q16, q17, [x17]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h

    // K iter 1
    add     x17, x17, x25
    dup     v5.8h, v4.h[1]
    ldp     q16, q17, [x17]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h

    // K iter 2
    add     x17, x17, x25
    dup     v5.8h, v4.h[2]
    ldp     q16, q17, [x17]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h

    // K iter 3
    add     x17, x17, x25
    dup     v5.8h, v4.h[3]
    ldp     q16, q17, [x17]
    fmla    v0.8h, v5.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h

    add     x16, x16, #1
    cmp     x16, x27
    b.lt    .Lmatmul_k_loop_16_unrolled

.Lmatmul_k_remainder_16:
    cbz     x28, .Lmatmul_store_16
    lsl     x16, x27, #2

.Lmatmul_k_remain_loop_16:
    cmp     x16, x23
    b.ge    .Lmatmul_store_16

    add     x17, x11, x16, lsl #1
    ldr     h4, [x17]
    dup     v4.8h, v4.h[0]

    mul     x17, x16, x25
    add     x17, x21, x17
    add     x17, x17, x13, lsl #1

    ldp     q16, q17, [x17]
    fmla    v0.8h, v4.8h, v16.8h
    fmla    v1.8h, v4.8h, v17.8h

    add     x16, x16, #1
    b       .Lmatmul_k_remain_loop_16

.Lmatmul_store_16:
    stp     q0, q1, [x15]

    add     x13, x13, #16
    b       .Lmatmul_col_loop

.Lmatmul_col_8:
    // Check if we have at least 8 columns remaining
    add     x14, x13, #8
    cmp     x14, x24
    b.gt    .Lmatmul_col_scalar

    // Load current C values (1 vector of 8 f16)
    add     x15, x12, x13, lsl #1
    ldr     q0, [x15]

    // K loop with 4x unrolling for 8 columns
    mov     x16, #0
    cbz     x27, .Lmatmul_k_remainder_8

.Lmatmul_k_loop_8_unrolled:
    add     x17, x11, x16, lsl #3
    ldr     d4, [x17]

    lsl     x8, x16, #2
    mul     x17, x8, x25
    add     x17, x21, x17
    add     x17, x17, x13, lsl #1

    // K iter 0
    dup     v5.8h, v4.h[0]
    ldr     q16, [x17]
    fmla    v0.8h, v5.8h, v16.8h

    // K iter 1
    add     x17, x17, x25
    dup     v5.8h, v4.h[1]
    ldr     q16, [x17]
    fmla    v0.8h, v5.8h, v16.8h

    // K iter 2
    add     x17, x17, x25
    dup     v5.8h, v4.h[2]
    ldr     q16, [x17]
    fmla    v0.8h, v5.8h, v16.8h

    // K iter 3
    add     x17, x17, x25
    dup     v5.8h, v4.h[3]
    ldr     q16, [x17]
    fmla    v0.8h, v5.8h, v16.8h

    add     x16, x16, #1
    cmp     x16, x27
    b.lt    .Lmatmul_k_loop_8_unrolled

.Lmatmul_k_remainder_8:
    cbz     x28, .Lmatmul_store_8
    lsl     x16, x27, #2

.Lmatmul_k_remain_loop_8:
    cmp     x16, x23
    b.ge    .Lmatmul_store_8

    add     x17, x11, x16, lsl #1
    ldr     h4, [x17]
    dup     v4.8h, v4.h[0]

    mul     x17, x16, x25
    add     x17, x21, x17
    add     x17, x17, x13, lsl #1

    ldr     q16, [x17]
    fmla    v0.8h, v4.8h, v16.8h

    add     x16, x16, #1
    b       .Lmatmul_k_remain_loop_8

.Lmatmul_store_8:
    str     q0, [x15]

    add     x13, x13, #8
    b       .Lmatmul_col_loop

.Lmatmul_col_scalar:
    // Handle remaining columns (< 8) with scalar operations
    cmp     x13, x24
    b.ge    .Lmatmul_next_row

    add     x15, x12, x13, lsl #1   // C[i, j]

    // Initialize with current C value
    ldr     h0, [x15]

    mov     x16, #0

.Lmatmul_k_scalar:
    cmp     x16, x23
    b.ge    .Lmatmul_store_scalar

    // A[i, kk]
    add     x17, x11, x16, lsl #1
    ldr     h4, [x17]

    // B[kk, j]
    mul     x17, x16, x25
    add     x17, x21, x17
    add     x17, x17, x13, lsl #1
    ldr     h5, [x17]

    // FMA
    fmul    h5, h4, h5
    fadd    h0, h0, h5

    add     x16, x16, #1
    b       .Lmatmul_k_scalar

.Lmatmul_store_scalar:
    str     h0, [x15]

    add     x13, x13, #1
    b       .Lmatmul_col_scalar

.Lmatmul_next_row:
    add     x9, x9, #1
    b       .Lmatmul_row_loop

.Lmatmul_done:
    // Restore callee-saved registers
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// f16_dot_product_asm
// Computes dot product of two f16 vectors using native f16 NEON
// Optimized with loop unrolling and pipelining
//
// Arguments:
//   x0 = pointer to vector A (n f16 elements)
//   x1 = pointer to vector B (n f16 elements)
//   x2 = n (number of elements)
//
// Returns:
//   Returns f32 in s0 for better precision
// ============================================================================
_f16_dot_product_asm:
    // Initialize 4 accumulators for better pipelining
    movi    v0.8h, #0               // acc0
    movi    v1.8h, #0               // acc1
    movi    v2.8h, #0               // acc2
    movi    v3.8h, #0               // acc3

    // Check if we have at least 32 elements for unrolled loop
    cmp     x2, #32
    b.lt    .Ldot_16

    // Calculate number of 32-element blocks
    lsr     x3, x2, #5              // x3 = n / 32

    // Main loop - process 32 elements per iteration (4x8)
.Ldot_loop32:
    // Load 32 elements from A
    ldp     q4, q5, [x0], #32       // A[0:16]
    ldp     q6, q7, [x0], #32       // A[16:32]

    // Load 32 elements from B
    ldp     q16, q17, [x1], #32     // B[0:16]
    ldp     q18, q19, [x1], #32     // B[16:32]

    // FMA into 4 separate accumulators
    fmla    v0.8h, v4.8h, v16.8h
    fmla    v1.8h, v5.8h, v17.8h
    fmla    v2.8h, v6.8h, v18.8h
    fmla    v3.8h, v7.8h, v19.8h

    subs    x3, x3, #1
    b.ne    .Ldot_loop32

    // Combine accumulators: v0 = v0 + v1 + v2 + v3
    fadd    v0.8h, v0.8h, v1.8h
    fadd    v2.8h, v2.8h, v3.8h
    fadd    v0.8h, v0.8h, v2.8h

    // Update remaining count
    and     x2, x2, #31

.Ldot_16:
    // Check if we have 16 elements
    cmp     x2, #16
    b.lt    .Ldot_8

    // Process 16 elements
    ldp     q4, q5, [x0], #32
    ldp     q16, q17, [x1], #32
    fmla    v0.8h, v4.8h, v16.8h
    fmla    v0.8h, v5.8h, v17.8h

    sub     x2, x2, #16

.Ldot_8:
    // Check if we have 8 elements
    cmp     x2, #8
    b.lt    .Ldot_small

    // Process 8 elements
    ldr     q4, [x0], #16
    ldr     q16, [x1], #16
    fmla    v0.8h, v4.8h, v16.8h

    sub     x2, x2, #8

.Ldot_small:
    // Handle remaining elements (< 8) one by one
    cbz     x2, .Ldot_reduce

.Ldot_scalar:
    ldr     h4, [x0], #2
    ldr     h16, [x1], #2
    fmul    h4, h4, h16
    // Add to first lane of v0
    dup     h5, v0.h[0]
    fadd    h5, h5, h4
    ins     v0.h[0], v5.h[0]

    subs    x2, x2, #1
    b.ne    .Ldot_scalar

.Ldot_reduce:
    // Horizontal sum: reduce 8 f16 lanes to 1 f16
    faddp   v0.8h, v0.8h, v0.8h     // [a0+a1, a2+a3, a4+a5, a6+a7, ...]
    faddp   v0.4h, v0.4h, v0.4h     // [s0+s1, s2+s3, ...]
    faddp   h0, v0.2h               // final sum in h0

    // Convert to f32 for return (better precision for Rust)
    fcvt    s0, h0

    ret

// ============================================================================
// f16_vector_add_asm
// In-place vector addition: a[i] += b[i] for all i
// Uses native f16 NEON with 4x unrolling (32 elements per iteration)
//
// Arguments:
//   x0 = pointer to vector A (n f16 elements, in/out)
//   x1 = pointer to vector B (n f16 elements)
//   x2 = n (number of elements)
// ============================================================================
_f16_vector_add_asm:
    // Check if we have at least 32 elements for unrolled loop
    cmp     x2, #32
    b.lt    .Ladd_16

    // Calculate number of 32-element blocks
    lsr     x3, x2, #5              // x3 = n / 32

    // Main loop - process 32 elements per iteration (4x8)
.Ladd_loop32:
    // Load 32 elements from A
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]

    // Load 32 elements from B
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32

    // Add: A += B
    fadd    v0.8h, v0.8h, v4.8h
    fadd    v1.8h, v1.8h, v5.8h
    fadd    v2.8h, v2.8h, v6.8h
    fadd    v3.8h, v3.8h, v7.8h

    // Store results back to A
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32

    subs    x3, x3, #1
    b.ne    .Ladd_loop32

    // Update remaining count
    and     x2, x2, #31

.Ladd_16:
    // Check if we have 16 elements
    cmp     x2, #16
    b.lt    .Ladd_8

    // Process 16 elements
    ldp     q0, q1, [x0]
    ldp     q4, q5, [x1], #32
    fadd    v0.8h, v0.8h, v4.8h
    fadd    v1.8h, v1.8h, v5.8h
    stp     q0, q1, [x0], #32

    sub     x2, x2, #16

.Ladd_8:
    // Check if we have 8 elements
    cmp     x2, #8
    b.lt    .Ladd_scalar

    // Process 8 elements
    ldr     q0, [x0]
    ldr     q4, [x1], #16
    fadd    v0.8h, v0.8h, v4.8h
    str     q0, [x0], #16

    sub     x2, x2, #8

.Ladd_scalar:
    // Handle remaining elements (< 8) one by one
    cbz     x2, .Ladd_done

.Ladd_scalar_loop:
    ldr     h0, [x0]
    ldr     h1, [x1], #2
    fadd    h0, h0, h1
    str     h0, [x0], #2

    subs    x2, x2, #1
    b.ne    .Ladd_scalar_loop

.Ladd_done:
    ret
