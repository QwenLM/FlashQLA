__device__ __forceinline__ unsigned short pack_bf16(float value) {
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}
__device__ __forceinline__ unsigned combine(unsigned short lo, unsigned short hi) {
    return unsigned(lo) | (unsigned(hi) << 16);
}
__device__ __forceinline__ unsigned pair(const unsigned short *p) { return combine(p[0], p[1]); }

// A CTA owns one 32-token chunk of K and its four consecutive value heads.
// Read the original sequence boundaries even when AutoCP splits the main loop.
extern "C" __global__ void grouped_prepare(const unsigned *keys, const float *beta,
                                           const float *log_gate, unsigned short *inverse,
                                           float *gate_sum, const int *offsets, const int *chunks,
                                           int key_heads) {
    const int group = blockIdx.x % key_heads, chunk = blockIdx.x / key_heads;
    const int seq = chunks[2 * chunk];
    const int token0 = offsets[seq] + chunks[2 * chunk + 1] * 32;
    const int valid = offsets[seq + 1] - token0;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, heads = key_heads * 4;
    // Packed pairs of BF16. A small row skew avoids shared bank collisions.
    __shared__ __align__(16) unsigned packed[32][68];
    __shared__ float gram[32][32];
    __shared__ float weights[4][32];
    // Two aligned 16-byte transfers per thread cover the packed key tile.
    for (int i = threadIdx.x; i < 32 * 16; i += 256) {
        const int row = i / 16, word = (i % 16) * 4;
        const unsigned *source =
            keys + (((long long)token0 + (row < valid ? row : 0)) * key_heads + group) * 64 + word;
        *reinterpret_cast<uint4 *>(&packed[row][word]) =
            row < valid ? *reinterpret_cast<const uint4 *>(source) : make_uint4(0, 0, 0, 0);
    }
    // One lane owns a token and fetches the four adjacent value heads together.
    if (warp == 0) {
        const long long idx = ((long long)token0 + lane) * heads + group * 4;
        float4 b = make_float4(0, 0, 0, 0), g = make_float4(0, 0, 0, 0);
        if (lane < valid) {
            b = *reinterpret_cast<const float4 *>(beta + idx);
            g = *reinterpret_cast<const float4 *>(log_gate + idx);
        }
        weights[0][lane] = b.x;
        weights[1][lane] = b.y;
        weights[2][lane] = b.z;
        weights[3][lane] = b.w;
#pragma unroll
        for (int stride = 1; stride < 32; stride *= 2) {
            float4 prev = make_float4(
                __shfl_up_sync(0xffffffff, g.x, stride), __shfl_up_sync(0xffffffff, g.y, stride),
                __shfl_up_sync(0xffffffff, g.z, stride), __shfl_up_sync(0xffffffff, g.w, stride));
            if (lane >= stride) {
                g.x += prev.x;
                g.y += prev.y;
                g.z += prev.z;
                g.w += prev.w;
            }
        }
        if (lane < valid)
            *reinterpret_cast<float4 *>(gate_sum + idx) = g;
    }
    __syncthreads();

    // Each warp computes one 16 x 8 tile of the 32 x 32 Gram matrix.
    // The inverse consumes only the two diagonal blocks and the lower-left block.
    if (warp != 2 && warp != 3) {
        const int r = (warp / 4) * 16 + lane / 4;
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
        for (int k = 0; k < 64; k += 8) {
            // Four row-major 8x8 matrices describe A. Two describe the rows of K used for B.
            const unsigned addr_a = static_cast<unsigned>(
                __cvta_generic_to_shared(&packed[(warp / 4) * 16 + lane % 16][k + (lane / 16) * 4]));
            const unsigned addr_b = static_cast<unsigned>(
                __cvta_generic_to_shared(&packed[(warp % 4) * 8 + lane % 8][k + ((lane / 8) % 2) * 4]));
            unsigned a0, a1, a2, a3, b0, b1;
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(addr_a)
                : "memory");
            asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b0), "=r"(b1)
                : "r"(addr_b)
                : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const int c = (warp % 4) * 8 + (lane % 4) * 2;
        gram[r][c] = d0;
        gram[r][c + 1] = d1;
        gram[r + 8][c] = d2;
        gram[r + 8][c + 1] = d3;
    }
    __syncthreads();

    const int head = warp / 2, diag = warp % 2, col = lane % 16;
    // Invert the two 16x16 diagonal blocks independently in FP32.
    // Each lane holds one inverse column; each row only depends on earlier rows.
    __shared__ __align__(16) unsigned short sub[4][4][16][16];
    // The two half-warps accumulate adjacent rows simultaneously. The odd row
    // needs only one additional FMA when the even row becomes available.
    float inv_col[16];
    const int half = lane / 16;
#pragma unroll
    for (int first = 0; first < 16; first += 2) {
        const int row = diag * 16 + first + half;
        const float beta_row = weights[head][row];
        float acc = 0;
#pragma unroll
        for (int j = 0; j < first; ++j)
            acc = fmaf(gram[row][diag * 16 + j], inv_col[j], acc);
        const float even = __shfl_sync(0xffffffff, fmaf(-beta_row, acc, float(first == col)), col);
        if (half)
            acc = fmaf(gram[row][diag * 16 + first], even, acc);
        const float odd = fmaf(-beta_row, acc, float(first + 1 == col));
        inv_col[first] = even;
        inv_col[first + 1] = __shfl_sync(0xffffffff, odd, col + 16);
        sub[head][diag][first + half][col] = pack_bf16(half ? odd : even);
        if (diag == 1)
            sub[head][2][first + half][col] = pack_bf16(-beta_row * gram[row][col]);
    }
    __syncthreads();

// The lower-left inverse block is inv(L11) * (-L10) * inv(L00).
// Two warps cover its 16x16 output, eight columns at a time.
#pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        const int low = lane / 4, p = (lane % 4) * 2;
        const int lhs = stage == 0 ? 1 : 3, rhs = stage == 0 ? 2 : 0;
        const unsigned a0 = pair(sub[head][lhs][low] + p), a1 = pair(sub[head][lhs][low + 8] + p);
        const unsigned a2 = pair(sub[head][lhs][low] + p + 8),
                       a3 = pair(sub[head][lhs][low + 8] + p + 8);
        const int destcol = diag * 8 + low;
        unsigned b0 = combine(sub[head][rhs][p][destcol], sub[head][rhs][p + 1][destcol]);
        unsigned b1 = combine(sub[head][rhs][p + 8][destcol], sub[head][rhs][p + 9][destcol]);
        float z0 = 0, z1 = 0, z2 = 0, z3 = 0;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(z0), "+f"(z1), "+f"(z2), "+f"(z3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        const int cc = diag * 8 + p;
        const int dst = stage == 0 ? 3 : 2;
        sub[head][dst][low][cc] = pack_bf16(z0);
        sub[head][dst][low][cc + 1] = pack_bf16(z1);
        sub[head][dst][low + 8][cc] = pack_bf16(z2);
        sub[head][dst][low + 8][cc + 1] = pack_bf16(z3);
        __syncthreads();
    }
    // Adjacent lanes write adjacent 16-byte vectors, across all four value heads.
    for (int i = threadIdx.x; i < 512; i += 256) {
        const int row = i / 16, h = (i / 4) % 4, column = (i % 4) * 8;
        const int block = row < 16 ? 0 : (column < 16 ? 2 : 1);
        uint4 value = make_uint4(0, 0, 0, 0);
        if (row >= 16 || column < 16)
            value = *reinterpret_cast<const uint4 *>(&sub[h][block][row % 16][column % 16]);
        if (row < valid)
            *reinterpret_cast<uint4 *>(
                inverse + (((long long)token0 + row) * heads + group * 4 + h) * 32 + column) = value;
    }
}
