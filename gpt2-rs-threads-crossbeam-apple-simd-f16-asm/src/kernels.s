// ARM64 NEON f16 kernels for GPT-2
// Optimized assembly for Apple Silicon

.global _f16_dot_product
.global _f16_vector_add_inplace

.text
.align 4

// ============================================================================
// f16_dot_product
// Computes dot product of two f16 vectors
// Returns result via pointer (for ABI compatibility with half::f16 which is u16)
//
// Arguments:
//   x0 = pointer to result (1 u16, will be written with f16 bits)
//   x1 = pointer to vector A (n f16 elements)
//   x2 = pointer to vector B (n f16 elements)
//   x3 = n (number of elements)
// ============================================================================
_f16_dot_product:
    // Initialize accumulator to zero
    movi    v0.8h, #0               // v0 = [0,0,0,0,0,0,0,0] sum accumulator

    // Handle case where n < 8
    cmp     x3, #8
    b.lt    .Ldot_small

    // Calculate number of full 8-element blocks
    lsr     x4, x3, #3              // x4 = n / 8

    // Main loop - process 8 elements per iteration
.Ldot_loop8:
    ldr     q1, [x1], #16           // v1 = A[i:i+8], advance by 16 bytes
    ldr     q2, [x2], #16           // v2 = B[i:i+8], advance by 16 bytes
    fmla    v0.8h, v1.8h, v2.8h     // v0 += v1 * v2

    subs    x4, x4, #1
    b.ne    .Ldot_loop8

    // Handle remaining elements (n % 8)
    and     x3, x3, #7              // x3 = remaining count

.Ldot_small:
    cbz     x3, .Ldot_reduce

    // Process remaining elements one by one
.Ldot_scalar:
    ldr     h1, [x1], #2
    ldr     h2, [x2], #2
    fmul    h3, h1, h2
    // Add to first lane of v0
    mov     h4, v0.h[0]
    fadd    h4, h4, h3
    mov     v0.h[0], h4

    subs    x3, x3, #1
    b.ne    .Ldot_scalar

.Ldot_reduce:
    // Horizontal sum: reduce 8 lanes to 1
    // v0 = [a0, a1, a2, a3, a4, a5, a6, a7]

    // Pairwise add within vector
    faddp   v0.8h, v0.8h, v0.8h
    faddp   v0.4h, v0.4h, v0.4h
    faddp   h0, v0.2h
    // h0 = final sum

    // Store result as u16 bits to output pointer
    str     h0, [x0]

    ret

// ============================================================================
// f16_vector_add_inplace
// Adds two f16 vectors: A += B
//
// Arguments:
//   x0 = pointer to vector A (n f16 elements, modified in place)
//   x1 = pointer to vector B (n f16 elements)
//   x2 = n (number of elements)
// ============================================================================
_f16_vector_add_inplace:
    // Handle case where n < 8
    cmp     x2, #8
    b.lt    .Ladd_small

    // Calculate number of full 8-element blocks
    lsr     x3, x2, #3              // x3 = n / 8

    // Main loop - process 8 elements per iteration
.Ladd_loop8:
    ldr     q0, [x0]                // v0 = A[i:i+8]
    ldr     q1, [x1], #16           // v1 = B[i:i+8], advance B
    fadd    v0.8h, v0.8h, v1.8h     // v0 = A + B
    str     q0, [x0], #16           // Store result, advance A

    subs    x3, x3, #1
    b.ne    .Ladd_loop8

    // Handle remaining elements (n % 8)
    and     x2, x2, #7              // x2 = remaining count

.Ladd_small:
    cbz     x2, .Ladd_done

    // Process remaining elements one by one
.Ladd_scalar:
    ldr     h0, [x0]
    ldr     h1, [x1], #2
    fadd    h0, h0, h1
    str     h0, [x0], #2

    subs    x2, x2, #1
    b.ne    .Ladd_scalar

.Ladd_done:
    ret
